# Big Data Cup 2027

Analysis and modeling of goalie and puck tracking data for the 2027 Stathletes Big Data Cup.

## Prerequisites

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs the right Python version.

## Installation

1. **Clone the repository** and enter it:

   ```bash
   git clone <repo-url>
   cd big-data-cup-2027
   ```

2. **Install** dependencies:

   ```bash
   uv sync --all-extras
   ```

3. (Optional) Install the pre-commit hooks:

   ```bash
   uv run pre-commit install
   ```

## Data

The competition data isn't in this repository. Download it from the [Big Data Cup data page](https://stathletes.com/big-data-cup/data-documentation) and put the JSON files in `data/raw/`:

```text
data/raw/
├── HK_GL_P0001_S0001.json
├── HK_GL_P0001_S0002.json
└── ...
```
