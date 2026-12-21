# Inventory Discovery Agent

Planning-time agent that discovers advertising inventory. A planner sends a brief — query, budget, targeting, inventory type, floor price, and flight dates. The service filters the catalog, retrieves supporting notes with RAG, and ranks the remaining opportunities with explanations.

The local MVP runs without Vertex AI or Cloud SQL. Production uses Cloud Run, Cloud SQL for PostgreSQL, Secret Manager, and Vertex AI Gemini plus embeddings.

## Architecture

```
MCP client / HTTP caller
        |
        v
FastAPI  -- POST /discover, GET /health, inventory helpers
   |
   +-- MCP streamable HTTP at /mcp
   |     tools: discover_inventory, list_inventory, get_inventory
   |
   v
Discovery agent
   1. hard filters (budget, floor, geo, demo, interest, type, flight)
   2. hybrid retrieval (keyword overlap + embedding similarity)
   3. Gemini ranking with a bounded prompt
   4. ranked opportunities and filter reasons
```

Stores and models are interfaces:

- `memory` store for local runs and tests; `postgres` for Cloud SQL
- mock embeddings and mock Gemini for local runs and tests
- Vertex AI embeddings and Gemini when `EMBEDDING_PROVIDER=vertex` and `GEMINI_PROVIDER=vertex`

Embeddings are stored as JSON arrays and scored in process. That keeps the MVP portable. pgvector can replace the cosine step later without changing the agent.

Estimated flight cost is `floor_cpm * estimated_impressions / 1000`. A record is dropped when that estimate exceeds the budget, or when its floor CPM exceeds `max_floor_price`.

## Local setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/eddieabasi/inventory-discovery-agent.git
cd inventory-discovery-agent
cp .env.example .env
uv sync
uv run pytest
uv run uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Defaults in `.env.example` use the in-memory store, mock embeddings, and mock Gemini. The process seeds demo inventory on startup.

Health check:

```bash
curl -s http://127.0.0.1:8080/health
```

## Try a discovery request

```bash
curl -s http://127.0.0.1:8080/discover \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "Reach sports fans in the US during February with connected TV",
    "budget": 15000,
    "max_floor_price": 30,
    "inventory_types": ["ctv", "video"],
    "targeting": {
      "geos": ["US"],
      "demos": ["18-24", "25-34", "35-49"],
      "interests": ["sports", "fitness"]
    },
    "availability": {"start": "2026-02-01", "end": "2026-02-28"},
    "limit": 3
  }'
```

Example response shape:

```json
{
  "request_id": "…",
  "query": "Reach sports fans in the US during February with connected TV",
  "opportunities": [
    {
      "inventory": {"id": "inv-ctv-sports-us", "name": "US Sports Live CTV"},
      "score": 82.4,
      "explanation": "US Sports Live CTV scored …",
      "matched_criteria": ["type ctv", "interest overlap fitness, sports"],
      "estimated_cost": 14000.0,
      "retrieval_score": 0.71
    }
  ],
  "filtered_out": [
    {"inventory_id": "inv-ctv-premiere-us", "name": "US Premiere Night CTV", "reasons": ["floor CPM 48.0 exceeds max floor price 30.0"]}
  ],
  "retrieval_notes": "Retrieved 6 chunks after filtering; …",
  "model": "mock-gemini",
  "candidate_count": 2
}
```

Scores and order come from the mock ranker locally. With Vertex Gemini, explanations come from the model and unknown inventory ids are ignored.

Other local endpoints:

- `GET /inventory` — list seeded records
- `GET /inventory/{id}` — fetch one record
- `POST /inventory/seed` — reload demo inventory and recompute embeddings

MCP clients connect to `http://127.0.0.1:8080/mcp` and call `discover_inventory` with the same constraints as flat tool arguments (`geos`, `demos`, `interests`, `availability_start`, `availability_end`).

If `DISCOVERY_API_TOKEN` is set, send `Authorization: Bearer <token>` or `X-Api-Token: <token>` on `/discover`, inventory routes, and `/mcp`. `/health` stays open for probes. Use `X-Api-Token` when Cloud Run IAM already occupies the `Authorization` header.

## Seed data

Demo records live in `app/data/inventory.json`. Supporting notes live in `app/data/knowledge.json`.

```bash
uv run python scripts/seed_inventory.py
```

With `INVENTORY_STORE=memory`, the script seeds that process only. The API server seeds itself on startup. With `INVENTORY_STORE=postgres`, the script writes Cloud SQL / PostgreSQL.

## Configuration

| Variable | Local default | Purpose |
| --- | --- | --- |
| `APP_ENV` | `local` | `local`, `test`, or `production` |
| `INVENTORY_STORE` | `memory` | `memory` or `postgres` |
| `GEMINI_PROVIDER` | `mock` | `mock` or `vertex` |
| `EMBEDDING_PROVIDER` | `mock` | `mock` or `vertex` |
| `DATABASE_URL` | empty | PostgreSQL URL, including Cloud SQL sockets |
| `DATABASE_URL_SECRET` | empty | Secret Manager resource if `DATABASE_URL` is unset |
| `GOOGLE_CLOUD_PROJECT` | empty | Required for Vertex |
| `GOOGLE_CLOUD_LOCATION` | `us-central1` | Vertex region |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Ranking model |
| `EMBEDDING_MODEL` | `text-embedding-004` | Embedding model |
| `DISCOVERY_API_TOKEN` | empty | Optional bearer token |
| `MCP_ALLOWED_HOSTS` | localhost variants | MCP DNS-rebinding allowlist |
| `MCP_ALLOWED_ORIGINS` | local origins | MCP Origin allowlist |

No credentials are hardcoded. Production should inject `DATABASE_URL` and `DISCOVERY_API_TOKEN` from Secret Manager, and use the Cloud Run service account for Vertex AI. Application Default Credentials are used; do not bake a service-account key into the image.

## Tests

```bash
uv sync
uv run pytest
```

Tests mock Gemini and embeddings. They do not need GCP credentials, Vertex AI, or Cloud SQL. Coverage includes filters, ranking, retrieval, prompt construction, API routes, MCP tools, and a sports-flight storyboard.

## GCP deployment

These commands are documentation only. Creating Cloud SQL, Artifact Registry, Cloud Run, or Secret Manager resources can incur cost. This repository does not create them.

### IAM

Runtime service account, least privilege:

- `roles/cloudsql.client` — connect to the instance
- `roles/secretmanager.secretAccessor` — read the database URL and API token
- `roles/aiplatform.user` — call Gemini and embedding models

Cloud Build / deployer, if you use the sample pipeline:

- `roles/run.admin`
- `roles/iam.serviceAccountUser` on the runtime service account
- `roles/artifactregistry.writer`

### Artifact Registry, secrets, and Cloud SQL

```bash
export PROJECT_ID=your-project
export REGION=us-central1

gcloud config set project "$PROJECT_ID"

gcloud services enable \
  run.googleapis.com \
  sqladmin.googleapis.com \
  secretmanager.googleapis.com \
  aiplatform.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com

gcloud artifacts repositories create inventory-discovery \
  --repository-format=docker \
  --location="$REGION"

gcloud iam service-accounts create inventory-discovery-run \
  --display-name="Inventory discovery Cloud Run"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:inventory-discovery-run@${PROJECT_ID}.iam.gserviceaccount.com" \
  --role="roles/cloudsql.client"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:inventory-discovery-run@${PROJECT_ID}.iam.gserviceaccount.com" \
  --role="roles/secretmanager.secretAccessor"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:inventory-discovery-run@${PROJECT_ID}.iam.gserviceaccount.com" \
  --role="roles/aiplatform.user"

gcloud sql instances create inventory-discovery-pg \
  --database-version=POSTGRES_16 \
  --tier=db-f1-micro \
  --region="$REGION"

gcloud sql databases create inventory --instance=inventory-discovery-pg
gcloud sql users create discovery --instance=inventory-discovery-pg --password=REPLACE_ME

# Cloud Run connects over the Cloud SQL Unix socket.
printf '%s' "postgresql://discovery:REPLACE_ME@/inventory?host=/cloudsql/${PROJECT_ID}:${REGION}:inventory-discovery-pg" \
  | gcloud secrets create inventory-discovery-database-url --data-file=-

printf '%s' "REPLACE_WITH_A_LONG_RANDOM_TOKEN" \
  | gcloud secrets create inventory-discovery-api-token --data-file=-
```

After the service is deployed, seed Cloud SQL from a trusted admin environment that can reach the instance. The sample below uses the Cloud SQL Auth Proxy on localhost; start the proxy separately.

```bash
export INVENTORY_STORE=postgres
export EMBEDDING_PROVIDER=vertex
export GOOGLE_CLOUD_PROJECT="$PROJECT_ID"
export DATABASE_URL="postgresql://discovery:REPLACE_ME@127.0.0.1:5432/inventory"
uv run python scripts/seed_inventory.py
```

### Build and deploy to Cloud Run

```bash
export IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/inventory-discovery/inventory-discovery-agent:manual"

gcloud builds submit --tag "$IMAGE"

gcloud run deploy inventory-discovery-agent \
  --image="$IMAGE" \
  --region="$REGION" \
  --service-account="inventory-discovery-run@${PROJECT_ID}.iam.gserviceaccount.com" \
  --no-allow-unauthenticated \
  --add-cloudsql-instances="${PROJECT_ID}:${REGION}:inventory-discovery-pg" \
  --set-secrets="DATABASE_URL=inventory-discovery-database-url:latest,DISCOVERY_API_TOKEN=inventory-discovery-api-token:latest" \
  --set-env-vars="APP_ENV=production,INVENTORY_STORE=postgres,GEMINI_PROVIDER=vertex,EMBEDDING_PROVIDER=vertex,GOOGLE_CLOUD_PROJECT=${PROJECT_ID},GOOGLE_CLOUD_LOCATION=${REGION},MCP_ALLOWED_HOSTS=inventory-discovery-agent-XXXX.${REGION}.run.app,MCP_ALLOWED_ORIGINS=https://inventory-discovery-agent-XXXX.${REGION}.run.app"
```

Replace the Cloud Run hostname after the first deploy, then update the service. MCP rejects hosts outside `MCP_ALLOWED_HOSTS`.

`cloudbuild.yaml` is a sample pipeline for the same build and deploy. Wire a Cloud Build trigger to that file only after the Artifact Registry repository, service account, secrets, and Cloud SQL instance exist. The runtime service account still needs the IAM roles above. `--set-secrets` injects secret values as environment variables; the app also accepts `DATABASE_URL_SECRET` if you prefer to resolve the secret in process.

Call the private service with a Cloud Run identity token. When `DISCOVERY_API_TOKEN` is set, also send that value in `X-Api-Token`, because `Authorization` is used by Cloud Run IAM:

```bash
curl -H "Authorization: Bearer $(gcloud auth print-identity-token)" \
  -H "X-Api-Token: $DISCOVERY_API_TOKEN" \
  "$SERVICE_URL/health"
```

## Contributing

`main` is the deployable branch. Work on a feature branch and open a pull request into `main`.

```bash
git checkout main
git pull origin main
git checkout -b feature/short-description
uv sync
uv run pytest
git push -u origin feature/short-description
```

Open the pull request against `main`. GitHub Actions runs `uv sync` and `pytest` on pull requests.

## Limits

- Local ranking uses the deterministic mock, not a live Gemini model.
- Retrieval scores embeddings in process. The Postgres path does not require pgvector.
- The demo catalog is a small fixture set, not a live supply-side inventory feed.
- MCP host allowlisting must include the deployed hostname.
- This MVP does not book inventory or call an ad server.
