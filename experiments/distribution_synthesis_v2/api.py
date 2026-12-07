"""Resumable, bounded Responses API transport. No credentials in artifacts/logs."""
import asyncio
import os
import json
import sqlite3
from pathlib import Path

from g4.common import digest


class BudgetLimit(RuntimeError):
    pass


def usage_cost(raw):
    u = raw.get('usage') or {}
    if type(u.get('input_tokens')) is not int or type(u.get('output_tokens')) is not int:
        raise ValueError('Missing provider token usage')
    d = u.get('input_tokens_details') or {}
    cached, written = d.get('cached_tokens', 0), d.get('cache_write_tokens', 0)
    regular = u['input_tokens'] - cached - written
    if min(regular, cached, written, u['output_tokens']) < 0:
        raise ValueError('Invalid token usage')
    return (regular * .1 + cached * .01 + written * .125 + u['output_tokens'] * .5) / 1e6


def reservation(req):
    it = len(json.dumps(req['body'], ensure_ascii=False).encode()) + 4096
    ot = req['body']['max_output_tokens']
    return it, ot, (it * .125 + ot * .5) / 1e6


class Ledger:
    def __init__(self, path, identity, budget):
        self.db = sqlite3.connect(str(path), timeout=30)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS identity (value TEXT)')
        self.db.execute('''CREATE TABLE IF NOT EXISTS calls (
          id TEXT PRIMARY KEY, kind TEXT, arm TEXT, status TEXT, cost REAL,
          input_bound INTEGER, output_bound INTEGER, request TEXT, response TEXT, error TEXT)''')
        self.db.execute('CREATE TABLE IF NOT EXISTS seeds (arm TEXT, id TEXT, PRIMARY KEY(arm,id))')
        value = digest([identity, budget]); old = self.db.execute('SELECT value FROM identity').fetchone()
        if old and old[0] != value:
            raise ValueError('Campaign/budget changed')
        if not old:
            self.db.execute('INSERT INTO identity VALUES (?)', (value,))
        self.db.commit(); self.budget = budget

    def total(self):
        return float(self.db.execute('SELECT COALESCE(SUM(cost),0) FROM calls').fetchone()[0])

    def records(self):
        return [{'request': json.loads(req), 'status': status,
                 'response': json.loads(raw) if raw else None, 'cost': cost, 'error': error}
                for req, status, raw, cost, error in self.db.execute('SELECT request,status,response,cost,error FROM calls ORDER BY rowid')]

    def reserve(self, req):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            old = self.db.execute('SELECT request,status FROM calls WHERE id=?', (req['id'],)).fetchone()
            if old:
                if digest(json.loads(old[0])) != digest(req):
                    raise ValueError('Request mutated under an existing ID')
                if old[1] != 'succeeded':
                    raise RuntimeError('Prior call unresolved; inspect before retry')
                self.db.commit(); return False
            it, ot, cost = reservation(req)
            if self.total() + cost > self.budget['max_usd']:
                raise BudgetLimit('Money cap reached before dispatch')
            n = self.db.execute('SELECT COUNT(*) FROM calls').fetchone()[0]
            if n >= self.budget['max_requests']:
                raise BudgetLimit('Request cap reached before dispatch')
            if req['kind'] == 'generation':
                arm = req['arm']; ids = [c['seed_id'] for c in req['mapping'].values()]
                if len(ids) != len(set(ids)):
                    raise ValueError('Repeated seed inside request')
                used = self.db.execute('SELECT COUNT(*) FROM seeds WHERE arm=?', (arm,)).fetchone()[0]
                if used + len(ids) > self.budget['max_seeds'][arm]:
                    raise BudgetLimit('Arm seed cap reached')
                self.db.executemany('INSERT INTO seeds VALUES (?,?)', [(arm, sid) for sid in ids])
            self.db.execute('INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?)',
                            (req['id'], req['kind'], req['arm'], 'reserved', cost, it, ot,
                             json.dumps(req, ensure_ascii=False), None, None))
            self.db.commit(); return True
        except BaseException:
            self.db.rollback(); raise

    def finish(self, req, raw):
        cost = usage_cost(raw)
        old = self.db.execute('SELECT input_bound,output_bound FROM calls WHERE id=?', (req['id'],)).fetchone()
        self.db.execute('UPDATE calls SET status=?,cost=?,response=? WHERE id=?',
                        ('succeeded', cost, json.dumps(raw, ensure_ascii=False), req['id']))
        self.db.commit()
        if raw['usage']['input_tokens'] > old[0] or raw['usage']['output_tokens'] > old[1]:
            raise RuntimeError('Usage exceeded reserved token bound')

    def fail(self, req, reason, unknown=True):
        self.db.execute('UPDATE calls SET status=?,error=? WHERE id=?',
                        ('unknown' if unknown else 'failed', reason, req['id']))
        self.db.commit()

    def close(self):
        self.db.close()


async def run_requests(requests, ledger, notify, concurrency=8):
    from openai import AsyncOpenAI, APIStatusError
    key = os.environ.get('OPENAI_API_KEY', '').strip()
    if not key.startswith('sk-') or any(c.isspace() for c in key):
        raise ValueError('Set OPENAI_API_KEY to a valid API credential before synthesis')
    client = AsyncOpenAI(api_key=key, base_url='https://api.openai.com/v1', max_retries=0, timeout=180)
    del key
    pending, index, error = {}, 0, None
    try:
        while pending or (error is None and index < len(requests)):
            while error is None and index < len(requests) and len(pending) < concurrency:
                req = requests[index]
                try:
                    fresh = ledger.reserve(req)
                except BudgetLimit as exc:
                    if not pending:
                        error = exc
                    break
                except Exception as exc:
                    error = exc; break
                index += 1
                if not fresh:
                    continue
                pending[asyncio.create_task(client.responses.create(**req['body']))] = req
            if not pending:
                break
            done, _ = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                req = pending.pop(task)
                try:
                    raw = task.result().model_dump(mode='json')
                except Exception as exc:
                    reason = 'http_' + str(exc.status_code) if isinstance(exc, APIStatusError) else type(exc).__name__
                    ledger.fail(req, reason, unknown=not isinstance(exc, APIStatusError))
                    error = error or RuntimeError('API call failed; no automatic retry: ' + reason)
                    continue
                try:
                    ledger.finish(req, raw)
                except Exception as exc:
                    # Preserve the raw response even if its accounting is malformed.
                    ledger.db.execute('UPDATE calls SET response=? WHERE id=?', (json.dumps(raw), req['id']))
                    ledger.db.commit()
                    ledger.fail(req, type(exc).__name__)
                    error = error or exc
                notify({'event': 'api_complete', 'kind': req['kind'], 'arm': req['arm'],
                        'accounted_usd': ledger.total(), 'in_flight': len(pending)})
        if error:
            raise error
    finally:
        await client.close()
