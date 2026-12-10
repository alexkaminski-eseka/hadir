.PHONY: setup test lint seed train walkthrough security-proof chat day day-model hard-cases judge-eval eval compare api api-lan frontend frontend-dev image up

# Install the backend with its test and training extras into backend/.venv
setup:
	cd backend && uv sync --all-extras

test:
	cd backend && uv run pytest -q

lint:
	cd backend && uv run ruff check .

# Print the synthetic clinic and check it against the active risk model
seed:
	cd backend && uv run python ../data/seed.py

# Needs the public dataset at data/raw/Medical-Appointment-No-Shows.arff (never commit it).
# The top of data/train_risk_model.py says where to download it.
train:
	cd backend && uv run python ../data/train_risk_model.py --data ../data/raw/Medical-Appointment-No-Shows.arff

# The whole loop in the terminal, with a scripted agent and no LLM
walkthrough:
	cd backend && uv run python scripts/walkthrough.py

# Switch each critical control off in a temporary copy and check that a test fails
security-proof:
	cd backend && uv run python scripts/security_proof.py

# Talk to the agent in the terminal as a synthetic patient, with the settings in .env.
# For one small model call that checks the endpoint: add --check to the command.
chat:
	cd backend && uv run --env-file ../.env python scripts/chat.py

# One simulated day in the terminal with the agent set in .env: where each scripted patient
# ends, the ledger, the model calls and tokens, the run time and every failed turn
day:
	cd backend && uv run --env-file ../.env python scripts/simulate_day.py

# The same day with a model playing each patient in its own words (LLM_MODEL_PERSONA in
# .env). It is different every time, and every patient message is one more paid model call
day-model:
	cd backend && uv run --env-file ../.env python scripts/simulate_day.py --patients model

# Scripted patients written to find where the agent or the rules break, with the agent
# set in .env. Prints what code held and what the agent got wrong, case by case
hard-cases:
	cd backend && uv run --env-file ../.env python scripts/hard_cases.py

# The guard's test messages through the judge's model set in .env: what it caught, what it
# missed and what it flagged by mistake. Every message is one paid model call
judge-eval:
	cd backend && uv run --env-file ../.env python scripts/judge_eval.py

# Repeated runs with the agent set in .env, written to backend/evals/results/scorecard.md:
# the zero-tolerance gates, what code held and what the agent got wrong. The hard cases
# and whole simulated days are played several times, so this makes many paid model calls
eval:
	cd backend && uv run --env-file ../.env python scripts/run_evals.py

# Baseline against Hadir over 20 seeded days with the agent set in .env, written to
# backend/evals/results/value.md. Every probability in it is invented. About 300
# conversations, each turn a paid model call
compare:
	cd backend && uv run --env-file ../.env python scripts/compare.py

# Build the screens into frontend/dist (needs Node 20 or later). The API then serves them.
frontend:
	cd frontend && npm ci && npm run build

# The screens with hot reload on http://localhost:5173, passing /api to the API on port 8000
frontend-dev:
	cd frontend && npm run dev

# Run the API (and the built screens) on http://localhost:8000 with the settings in .env
api:
	cd backend && uv run --env-file ../.env uvicorn hadir.api.main:create --factory --port 8000

# The same, open to other devices on the same network, so that a phone can use the join
# link. It prints the address to use. Plain http: synthetic data, on a network you trust
api-lan:
	cd backend && uv run --env-file ../.env python scripts/serve.py

# Build the image: the screens first, then a slim Python image that serves them and the API
image:
	docker build -f backend/Dockerfile -t hadir .

# Run that image on http://localhost:8000 with the settings in .env. The clinic is kept in a
# volume, so it is still there after a restart
up:
	docker compose -f backend/compose.yaml up --build

# Still to come: score, dev
