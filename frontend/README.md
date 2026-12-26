# Strata application

From this directory, run `npm ci` and `npm run dev`. Open [localhost:3000](http://localhost:3000) to browse the committed Hurricane Harvey demo. Node.js 22 or later is recommended. The static demo requires no model weights or API credentials.

| Route | Purpose |
| --- | --- |
| `/` and `/zone` | Map, storm track and zone-level triage |
| `/tile` and `/batch` | Tile inspection and optional live uploads |
| `/review` | Review queue |
| `/report` and `/notes` | Situation report and system notes |

Demo inputs are in [src/data](src/data/) and [public](public/). The [Next.js reporting route](src/app/api/situation-report/route.ts) supports a deterministic report and optional server-side narrative generation.

The [Python FastAPI function](api/assess.py) serves live requests at `/api/assess/tile` and `/api/assess/batch` in the [Vercel configuration](vercel.json). Running Next.js alone serves the precomputed experience. The function needs compatible PyTorch checkpoints and its separately specified [CPU deployment dependencies](requirements.txt). Hosted code disables RemoteCLIP and Moondream2. Single-image reconstruction appears when the optional autoencoder weights load successfully.

See the [capability status](../FEATURE_STATUS.md) for what the published artifacts verify.
