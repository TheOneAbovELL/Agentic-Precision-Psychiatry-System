# Deployment and scaling

## Shape

```
browser ── nginx (rate limit, body limit, sticky balancing) ── app × N ── shared volume: run records, reports
                                                                │
                                                                └── read-only volume: trained model bundle
```

| Concern | How it is handled | Where |
|---|---|---|
| Load balancing | `ip_hash` across replicas, failed instances skipped for 15 s | `deploy/nginx.conf` |
| Back-pressure | above `QEEG_MAX_QUEUED` (16) waiting analyses a new upload gets 503 + `Retry-After` before the body is read | `api/ui.py` |
| Readiness | `/ready` returns 503 when no model is loaded or the queue is full; `/health` is liveness | `api/ui.py`, `api/app.py` |
| Abuse | 12 uploads per minute and 20 API requests per second per address | `deploy/nginx.conf` |
| Transfer size | gzip on responses over 1 KB; static files revalidated by ETag (304 when unchanged) | `api/ui.py` |
| Authentication | one shared API key (`X-API-Key`) | `QEEG_API_KEY` |

## Run

```powershell
$env:QEEG_API_KEY = "choose-a-long-random-value"
```

```powershell
docker compose -f deploy/docker-compose.yml up -d --build --scale app=2
```

Then open `http://127.0.0.1:8080`. The container files have **not been built or run**: Docker is not installed on
the development machine.

## Sizing

One analysis takes about 20 to 60 s of CPU on the development machine, and each instance runs one at a time
(`api.max_concurrent_runs`). Capacity is therefore roughly 1 to 3 analyses per minute per instance. Add instances for
throughput. Page views and result browsing are cheap by comparison. No load test has been run.

## Limits of this design

- Progress and cancellation are held in the process that runs the analysis, hence sticky balancing. Spreading one job
  queue across instances would need an external queue (for example Redis) and a separate worker service.
- Run records are files. Past some thousands of runs, move them to a database.
- One shared key means no user accounts, roles or per-user audit trail.
- No TLS in the compose file, no encryption at rest, no retention policy.

**This is a research prototype.** Use with real patients would need the items above, ethics and data-protection
approval, clinical validation and, depending on the country, medical-device registration.
