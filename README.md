# Big Data Cup 2027

Analysis and modeling of goalie and puck tracking data for the 2027 Stathletes Big Data Cup.

## Prerequisites

You need [uv](https://docs.astral.sh/uv/getting-started/installation/), which also installs the right Python version.

## Installation

1. **Clone the repository** and enter it:

   ```bash
   git clone https://github.com/miguelmendesduarte/big-data-cup-2027.git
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

## Usage

**Net Given Away** is the share of the net the goalie's body leaves open when the shot is released, minus what this goalie usually leaves open from that spot. A positive score means more open net than usual.

**Score every shot.** Save this as `scores.py` and run it with `uv run python scores.py`:

```python
from big_data_cup_2027.cleaning import clean_shots
from big_data_cup_2027.core.config import get_settings
from big_data_cup_2027.core.logs import configure_logging
from big_data_cup_2027.net_given_away import score_shots

settings = get_settings()
configure_logging(settings.log_level, settings.log_format)
scored = score_shots(clean_shots(settings), settings)

for shot in sorted(scored.shots, key=lambda s: -s.score_pts):
    print(
        f"{shot.shot_number}: {shot.open_pct:.0f}% open, "
        f"usually {shot.usual_pct:.0f}%, score {shot.score_pts:+.1f}"
    )
```

After a few log messages, the first score is the shot that gave away the most net:

```text
S0061: 50% open, usually 40%, score +10.8
```

**Redraw the report's figures** into `assets/figures/`:

```bash
uv run python -c "from big_data_cup_2027.core.config import get_settings; from big_data_cup_2027.viz.figures import save_figures; save_figures(get_settings())"
```

**Run the equipment check**, which repeats the scoring with rough pads, glove and blocker added. Install the notebook tools, then open `notebooks/equipment_sensitivity.ipynb` in your editor:

```bash
uv sync --group notebooks
```
