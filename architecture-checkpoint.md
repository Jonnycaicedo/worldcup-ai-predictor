# Architecture Checkpoint

## Overview

Data ingestion (scraper) → preprocessing (feature engineering) → model training (XGBoost) → web UI (Flask)

## Current Architecture Review

### Modules

| Component | Location | Lines | Status |
|-----------|----------|-------|--------|
| Scraper | `src/data/scraper.py` | 239 | Implemented |
| Preprocessor | `src/features/preprocessor.py` | 186 | Implemented |
| Predictor | `src/models/predictor.py` | stub | Pending |
| Web App | `src/web/app.py` | stub | Pending |
| Tests | `tests/test_scraper.py` | 108 | 6 tests |
| Tests | `tests/test_preprocessor.py` | 88 | 8 tests |

### Data Flow

```
Wikipedia HTML → scraper → raw CSV → preprocessor → features CSV → [predictor]
```

## Deep vs Shallow Analysis

### Scraper — Deep but Poorly Decomposed

- `_extract_knockout_matches` (lines 83–226): **144-line monolith** containing three nested function definitions (`is_venue`, `is_team_entry`, `extract_entries`) and duplicated dedup logic for Final rounds, regular rounds, and Third place.
- Bracket column indices (1, 2, 5, 6, 9, 10, 13, 14) are **magic numbers** scattered in logic — brittle against Wikipedia layout changes.
- The stage-by-stage extraction (R16, QF, SF, Final) iterates `df.iterrows()` **4 separate times** instead of once.

### Preprocessor — Shallow with Data Leakage

- **~85 lines of hardcoded data** (FIFA rankings, Elo ratings, hosts) mixed into the module — violates separation of logic and data.
- `_compute_features` (line 103–179) handles **all features in one loop** — adding a new feature means modifying the core method.
- Rolling stats (`_avg_last`, `_rate_last`) are private closures inside `_compute_features`, making them untestable in isolation.

### Both Modules

- No explicit **schema contract** between scraper output and preprocessor input — just implicit CSV column agreement.
- **File path coupling**: scraper writes to `data/raw/worldcup_{year}.csv`, preprocessor reads from same path — hardcoded in both.
- **Date format coupling**: scraper outputs `20 November 2022`, preprocessor parses with `"%d %B %Y"` — mismatch = silent NaN.

## Information Leakage

1. **Domain data in code**: `FIFA_RANKINGS`, `ELO_RATINGS`, `HOSTS` defined as module-level dicts in `preprocessor.py` — updating rankings means editing source code.
2. **Magic column numbers**: Bracket parser assumes fixed column positions from `pd.read_html` — undocumented, untested.
3. **Implicit cross-tournament accumulation**: Preprocessor accumulates `world_cup_experience` across years only when called with all years at once, but this behavior is implicit.
4. **Silent fallbacks**: Missing teams in ranking dicts get default values (50, 1700) with no warning.

## Three Alternative Designs

### Design A: Pipeline Orchestration

```
Config (dataclass) → PipelineOrchestrator
                         ├── ScraperModule    → raw CSV
                         ├── PreprocessorModule → features CSV
                         ├── TrainerModule     → model artifact
                         └── EvaluatorModule   → metrics
```

- **Pros**: Simple, clear data flow, each module independently testable, easy to swap implementations (e.g., CSV → database).
- **Cons**: Data passed through serialized files (I/O overhead), no in-memory caching between stages.
- **Best for**: Teams that want clear stage separation and reproducible artifacts at each step.

### Design B: Unified Data Manager (Repository)

```
DataManager (caches in-memory)
  ├── _scraper    (private)
  ├── _preprocessor (private)
  └── get_features(years) → DataFrame

WorldCupApp
  ├── DataManager
  ├── ModelService
  └── WebController
```

- **Pros**: Single entry point for all data needs, automatic caching, lazy loading.
- **Cons**: Tighter coupling, harder to test components in isolation, encourages bloat.
- **Best for**: Small teams wanting a single import for the whole pipeline.

### Design C: Plugin-Based Feature Engineering

```
FeatureEngine
  ├── FifaRankFeature      (reads data/rankings.json)
  ├── EloFeature           (reads data/elo.json)
  ├── RollingStatsFeature  (computes from match history)
  ├── ExperienceFeature    (tracks match count)
  └── HomeAdvantageFeature (reads hosts.json)

FeatureEngine.register(FifaRankFeature)
FeatureEngine.register(EloFeature)
result = engine.transform(matches_df)
```

- **Pros**: Each feature independently testable, easy to add/remove features via config, supports A/B feature testing.
- **Cons**: Overhead of plugin registration, more files, feature interaction is harder (e.g., combining rolling stats with experience).
- **Best for**: Research-heavy projects where feature experimentation is the primary activity.

## Recommended Hybrid (A + C)

```
src/
  pipeline/
    config.py           ← dataclass with all paths, year list, feature registry
    orchestrator.py     ← run() function: scrape → preprocess → train
  data/
    scraper.py          ← refactored: smaller methods, no magic numbers
    rankings.json       ← external FIFA rankings data
    elo.json            ← external Elo ratings data
    hosts.json          ← host nations per year
  features/
    engine.py           ← FeatureEngine: iterates registered plugins
    plugins/
      __init__.py       ← register all plugins
      base.py           ← abstract FeaturePlugin base class
      fifa_rank.py
      elo.py
      rolling_stats.py
      experience.py
      home_advantage.py
  models/
    predictor.py
  web/
    app.py
  visualization/
    plots.py
```

### Key Improvements

1. **Data externalized**: Rankings, Elo, hosts moved from code to JSON files in `data/`. Updating is data entry, not code change.
2. **Feature plugins**: Each feature is a standalone class with `fit()` / `transform()` interface — isolatable, testable, registerable.
3. **Pipeline config**: `Config` dataclass centralizes paths, years, active features.
4. **No magic numbers**: Bracket column offsets become named constants or config values.
5. **Schema contracts**: `TypedDict` or `@dataclass` for match records — clear, validated interfaces between stages.
6. **Cross-tournament experience**: Explicit accumulation logic with tests.

### Migration Path

1. Extract ranking/elo/host data to JSON files (15 min)
2. Create `FeaturePlugin` base class and `FeatureEngine` (30 min)
3. Refactor scraper: extract bracket column constants, decompose monolith (30 min)
4. Create `Config` dataclass and `orchestrator.py` (15 min)
5. Keep existing tests green, add plugin-level tests (15 min)

Total: ~2 hours for a complete architectural cleanup without changing external behavior.
