# Cienkie wrappery na `uv run rag ...` – na Windowsie bez make wpisz komendę z prawej strony.
# Dodatkowe argumenty: make ingest ARGS="--chunking fixed --recreate"

.PHONY: help setup pull pull_w up down check ingest ingest-rpg ask agent web eval eval-rpg eval-rpg-retrieval test lint reset-cache pull-reranker dashboard

DATA ?=
Q ?=
ARGS ?=
GOLDEN ?= eval/golden_rpg.jsonl

help: ## lista komend
	@grep -E '^[a-z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-12s %s\n", $$1,$$2}'

setup: ## instaluje zależności (uv) i tworzy .env
	uv sync
	@test -f .env || (cp .env.example .env && echo "Utworzono .env z .env.example")

pull: ## pobiera modele Ollamy z .env
	./scripts/pull_models.sh

pull_w: ## pobiera modele Ollamy z .env dla windowsa
	scripts\pull_models.bat

up: ## uruchamia Qdranta (Docker)
	docker compose up -d
	@echo "Dashboard Qdranta: http://localhost:6333/dashboard"

down: ## zatrzymuje Qdranta (dane zostają w wolumenie)
	docker compose down

pull-reranker: ## pobiera cross-encoder RERANK_MODEL z .env (do --rerank; bge-m3-int8: ~0,6 GB)
	uv run python -c "from rag.config import get_settings; from rag.rerank import load_reranker; load_reranker(get_settings().rerank_model)"
	@echo "Reranker gotowy (cache: ~/.cache/huggingface)."

check: ## smoke test: Ollama, modele, Qdrant, embedding, RAG, tool calling
	uv run rag check

rulebooks: ## pobiera podręczniki RPG do data/raw
	uv run ./scripts/fetch_data.py

ingest: ## indeksuje dokumenty z DATA_DIR (.env) albo DATA=ścieżka
	uv run rag ingest $(DATA)$(ARGS)

ingest-rpg: ## indeksuje podręczniki z data/raw w obu strategiach (rpg_structure i rpg_fixed)
	uv run rag ingest data/raw --chunking structure --collection rpg_structure --recreate
	uv run rag ingest data/raw --chunking fixed --collection rpg_fixed --recreate

ask: ## pytanie RAG: make ask Q="..."
	@test -n "$(Q)" || (echo 'Użycie: make ask Q="Twoje pytanie"' && exit 1)
	uv run rag ask "$(Q)" $(ARGS)

agent: ## agent z tool callingiem (interaktywnie albo Q="..."; ARGS=--no-web dla trybu offline)
	uv run rag agent $(if $(Q),"$(Q)",) $(ARGS)

web: ## test internetu bez LLM: make web Q="..." ARGS="--site reddit" np. make web Q="fireball 5e" ARGS="--site reddit"
	uv run rag web "$(Q)" $(ARGS)

eval: ## recall@k i MRR na złotym zbiorze (ARGS=--generate ocenia też odpowiedzi)
	uv run rag eval $(ARGS)

eval-rpg: ## porównuje chunking strukturalny (rpg_structure) i fixed (rpg_fixed) na $(GOLDEN) ARGS="--generate --hybrid"
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_fixed $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --level section $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_fixed --level section $(ARGS)

eval-rpg-retrieval: ## porównuje strategie wyszukiwania na rpg_structure (ARGS="--generate")
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --rerank $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --system-filter $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --rewrite $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid --rerank $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid --system-filter $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid --rewrite $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid --rewrite --hybrid-rewrite-mode 2 $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --rerank --system-filter $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --rerank --rewrite $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --system-filter --rewrite $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid --rerank --system-filter $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid --rerank --rewrite $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid --rerank --rewrite --hybrid-rewrite-mode 2 $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid --system-filter --rewrite $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid --system-filter --rewrite --hybrid-rewrite-mode 2 $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --rerank --system-filter --rewrite $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid --rerank --system-filter --rewrite $(ARGS)
	uv run rag eval --golden $(GOLDEN) --collection rpg_structure --hybrid --rerank --system-filter --rewrite --hybrid-rewrite-mode 2 $(ARGS)


dashboard: ## generuje docs/eval_dashboard.html z eval/results/*.json (ARGS="--run etykieta=glob")
	uv run python scripts/build_dashboard.py $(ARGS)

reset-cache: ## wykryj tryb structured output od nowa (np. po aktualizacji Ollamy)
	uv run rag reset-cache

test: ## testy jednostkowe (bez sieci)
	uv run pytest -q

lint: ## ruff
	uv run ruff check src tests
	uv run ruff format --check src tests