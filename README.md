# Maple Beacon

Maple Beacon adds cached, clearly labelled AI insights to recipient profiles
in Maple Atlas. For a grant recipient it produces:

- a short summary of who the recipient is, from an OpenAI web search, with
  sources;
- likely reasons the recipient received its funding, based on the programs
  and agreements in the government data;
- for individuals, an estimated category (student, researcher, entrepreneur,
  artist, farmer, other) with a confidence score;
- for public companies, a ticker and, where the company files with the SEC,
  annual revenue, net income and total assets from SEC EDGAR.

Each recipient is generated once and cached for everyone. Funding totals and
charts come from the Maple Data API, not from the AI.

Current milestone: `v0.1.0`

## Rules Beacon enforces

The prompt asks for these rules, and `insight.apply_rules` enforces them on
every response, whatever the model returns:

- **Individuals** get a web summary only when Beacon itself verifies it: it
  fetches the cited pages (https, public addresses only, at most 1.5 MB,
  redirects checked) and requires the person's full name together with their
  city, province or institution on the same page. The summary must be at
  most two sentences and may state only their role, institution and field.
  The model's own "confirmed" is never enough. Anything unverified fails
  closed: no summary and no sources, only the estimated category and
  grant-based insights.
- Individuals never get company or financial data. Their business number is
  never sent to the model (for people it belongs to their institution).
- **Organizations** never get a person category. Without sources, identity,
  ticker and financial claims are dropped.
- Financial highlights must cite one of the listed sources. SEC figures are
  attached only when the SEC company name matches the recipient.
- Each generation holds a claim token; a run that outlives its claim cannot
  overwrite a newer run's result.
- Every insight carries a label saying it is AI-generated and may be wrong.

Batch pre-generation skips individuals unless `--include-people` is passed.

## Architecture

```text
Atlas (browser)
  | GET/POST /api/beacon/v1/insights/{recipient_id}
  v
Nginx -> Maple Beacon (127.0.0.1:8100)
           |-- SQLite cache + generation log (/srv/maple-beacon/data)
           |-- Maple Data API (127.0.0.1:8000): recipient facts
           |-- OpenAI Responses API with web search
           `-- SEC EDGAR XBRL API (optional)
```

```text
src/maple_beacon/
├── app.py       HTTP API, visitor hashing, rate limits
├── service.py   cache-first orchestration
├── insight.py   prompt, output schema, publication rules
├── ledger.py    SEC EDGAR financials
├── store.py     SQLite cache and generation log
├── cli.py       beacon-pregenerate batch job
└── config.py    environment settings
```

## API

### `GET /v1/insights/{recipient_id}`

Returns the cached insight. `status` is `none`, `pending`, `ready` or
`failed`. `canGenerate` says whether a visitor may request one now. `stale`
is true for insights older than `BEACON_INSIGHT_MAX_AGE_DAYS` or made with an
older prompt version.

### `POST /v1/insights/{recipient_id}`

Starts a generation and returns `202` with `status: pending`. Atlas polls the
`GET` endpoint until it is `ready` or `failed`. A fresh cached insight is
returned with `200` and costs nothing. Returns `404` for an unknown recipient
(without using any quota), `429` at a daily limit, and `503` when no OpenAI key
is configured.

### `GET /health`

Reports whether generation is enabled and today's visitor generation count.

## Cost controls

- One generation per recipient at a time; later visitors share the result.
- `BEACON_DAILY_GENERATION_LIMIT` caps visitor generations per UTC day.
- `BEACON_PER_CLIENT_DAILY_LIMIT` caps generations per visitor per day.
  Visitors are identified by a salted, daily-rotating hash of the IP address
  from Cloudflare's `CF-Connecting-IP` header. Raw IP addresses are never
  stored. Forwarded headers are believed only from `BEACON_TRUSTED_PROXIES`
  (default `127.0.0.1,::1`, the local Nginx).
- Batch runs have their own cap (`--max-new`) and do not use up visitors'
  allowance.

Also set a monthly spending limit on the OpenAI project that owns the key.

## Development

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

Tests use a fake OpenAI client and mocked HTTP; they never use the network or
an API key.

## Deployment

On `zkserver`, next to the Data API:

```bash
sudo install -d -o zkoudijs -g zkoudijs -m 0750 /srv/maple-beacon /srv/maple-beacon/data
git clone https://git.zionkoudijs.com/studio-zk/maple/beacon.git /srv/maple-beacon/source
python3 -m venv /srv/maple-beacon/.venv
/srv/maple-beacon/.venv/bin/pip install -e /srv/maple-beacon/source
install -m 0600 /srv/maple-beacon/source/.env.example /srv/maple-beacon/beacon.env
# edit /srv/maple-beacon/beacon.env and add OPENAI_API_KEY
```

`/etc/systemd/system/maple-beacon.service`:

```ini
[Unit]
Description=Maple Beacon
After=network.target maple-data-api.service

[Service]
User=zkoudijs
EnvironmentFile=/srv/maple-beacon/beacon.env
ExecStart=/srv/maple-beacon/.venv/bin/uvicorn maple_beacon.app:app --host 127.0.0.1 --port 8100 --workers 1
Restart=on-failure
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=full
ReadWritePaths=/srv/maple-beacon/data

[Install]
WantedBy=multi-user.target
```

Run one worker: the cache lock and rate limits live in one SQLite database.

Add to the Atlas Nginx server block, before `location /api/`. The
`allow`/`deny` lines accept only connections from the Cloudflare Tunnel on the
same host (which sets `CF-Connecting-IP` itself), so nobody on the network
can reach Beacon directly with a forged visitor header. Other sites sharing
Nginx are unaffected:

```nginx
location /api/beacon/ {
    allow 127.0.0.1;
    allow ::1;
    deny all;
    proxy_pass http://127.0.0.1:8100/;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    proxy_set_header CF-Connecting-IP $http_cf_connecting_ip;
    proxy_connect_timeout 5s;
    proxy_read_timeout 30s;
}
```

Generation runs in the background, so the normal 30-second timeout is enough.

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now maple-beacon
curl http://127.0.0.1:8100/health
```

### Pre-generating top recipients

```bash
set -a; . /srv/maple-beacon/beacon.env; set +a
/srv/maple-beacon/.venv/bin/beacon-pregenerate --top 100 --max-new 25
```

Run it after each quarterly dataset refresh, or from a systemd timer.

## Data and licence

Funding facts come from the Government of Canada
[Proactive Disclosure - Grants and Contributions dataset](https://open.canada.ca/data/en/dataset/432527ab-7aac-45b5-81d6-7597107a7013),
licensed under the Open Government Licence - Canada. Financial figures come
from SEC EDGAR. AI summaries are generated with OpenAI and labelled as such.

Project code is licensed under the MIT License.
