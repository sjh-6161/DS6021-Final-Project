## Overview of AI Usage Throughout This Project

Generally, we tried to avoid using LLMs, instead relying on past labs and in class notebooks. Points where LLMs were used are outlined below.

### Data Preparation
- Generative AI was used to identify facilities that shared the same name, or that were functionally the same (i.e. free breakfast and free continental breakfast). Using an LLM for this felt appropriate, as LLMs are very good at identifying word similarity, and with over 800 total unique facility ids, manually parsing all of them felt impractical.
  - Prompt: "Attached is a csv of facility ids and names for hotels. Go through and give me a list of facility names that are functionally the same and should be grouped together". Some follow up was needed to clarify exactly what I meant.
  - The resulting groups were manually checked to verify that facility names included in each group were actually functionally the same.

### Modeling
- Used generative AI assistance to figure out the best / easiest way of determining the distance (in miles) between two sets of gps coordinates (for the # of events within a certain radius of a hotel). Ended up using the suggested `geopy` library's geodesic function. Read the documentation for `geodesic` to confirm it functions as expected.
  - Google search was something along the lines of "how to determine the distance between two sets of coordinates in python"
- Googled (and used LLM response) to figure out how to increase the output resolution for matplotlib figures in notebooks. This was just to improve the quality of plots shown on slides. Ended up using `plt.rcParams["figure.dpi"] = 300` (in the first cell of `model_selection.ipynb`)
  - Google search was "matplotlib increase image output resolution"



### Dashboard

**Tool:** Claude Opus 5.5, used in the standard Claude chat interface (not integrated into our development environment). Claude worked from a ZIP of the repo that we uploaded. Every change below was requested by us, then reviewed and applied by hand in VS Code.

#### 1. Building the dashboard
| # | What we asked for | What Claude did | Files |
|---|---|---|---|
| 1.1 | Study the repo and help create a dashboard | Read the notebooks and CSVs, asked which format (we chose Streamlit) and which pages to include, then wrote the app | `dashboard/app.py` |
| 1.2 | Four pages | **Hotel value finder** (map plus best/worst-value tables), **Amenity impact** (coefficient bar charts), **Single-hotel lookup** (actual vs. predicted, amenities that would raise the rate), **Model performance** (actual vs. predicted, residuals, price distribution, price by star rating) | `dashboard/app.py` |
| 1.3 | Run and requirements files | Added the dashboard's package list and a theme file for the accent color | `dashboard/requirements.txt`, `.streamlit/config.toml` |
| 1.4 | Fixes after Claude's own visual check | Changed the "Verdict" metric so a good value shows as green, replaced "0% of hotels…" with a value rank (#1 of 973), and rounded the percentages | `dashboard/app.py` |

#### 2. Repo structure and setup
| # | What we asked for | What Claude did | Files |
|---|---|---|---|
| 2.1 | Why the explorer showed `data\data` | Explained VS Code's "Compact Folders" display and the nested folder | — |
| 2.2 | Where the dashboard goes in the new layout | Updated every file path to `data/raw`, `data/processed` and `results/`, then moved the app into its own `dashboard/` folder | `dashboard/app.py` |
| 2.3 | Running the dashboard and pushing to GitHub | Explained the `pip install` and `streamlit run` commands, the fix for "module not found" (`python -m pip …`), and committing/pushing from VS Code | — |

#### 3. Coefficient labeling fix
| # | What happened | What was changed | Files |
|---|---|---|---|
| 3.1 | Claude found that `model_selection.ipynb` paired the Lasso coefficients with `X.columns`, but the `ColumnTransformer` outputs the numeric columns first. Every name after `total_facilities` was shifted. | Diagnosis only. Claude confirmed it by recomputing predictions: correct names were within ≈$0.30 per hotel, the old names off by ≈$12. | — |
| 3.2 | Correct the README | Replaced both coefficient tables with the corrected names (values unchanged), and added a note and a Dashboard section | `README.md` |
| 3.3 | Correct the results file without retraining | Relabeled the name columns. The coefficient text was copied character for character from the original and verified identical. | `results/model_coefficients.csv` |
| 3.4 | Prevent the bug in future runs | Changed the naming line to use `get_feature_names_out()`. The notebook was **not** re-run. | `notebooks/model_selection.ipynb` |
| 3.5 | Document the fix | Wrote a note covering the cause, the changes, what did not change (model, predictions, R²), how it was checked, and a table of old vs. corrected names | `docs/COEFFICIENT_LABEL_FIX.md` |

No model was retrained and no data leakage was introduced; only labels were changed.

#### 4. Dashboard wording and layout
| # | What we asked for | What Claude did | Files |
|---|---|---|---|
| 4.1 | Consistent price labels | Replaced the mixed wording ("average lowest nightly price", "nightly price") with "nightly price" everywhere, defined once in the header as the lowest advertised nightly rate for 2025 | `dashboard/app.py` |
| 4.2 | Cleaner header | Made the title larger with more spacing, put the authors on their own line under the title, made the description larger, and bolded/italicized **Goal**, **Nightly price** and **Model** (and fixed unclosed HTML tags) | `dashboard/app.py` |
| 4.3 | Residual explanation in math notation | Rewrote it as left-aligned math, $e_i = \text{Price}_{\text{Actual}} - \text{Price}_{\text{Predicted}}$, plus the meaning of $e_i < 0$ and $e_i > 0$, placed directly under the header | `dashboard/app.py` |
| 4.4 | Cleaner "About the model" section | Added a divider and a header, and turned the paragraph into bullet points | `dashboard/app.py` |
| 4.5 | Line breaks, italics, caption location | Explained the `"  \n"`, `<br>`, `<i>` and `*…*` syntax, and where the caption lives in the code | `dashboard/app.py` |
| 4.6 | Animated counters for the top metrics (test only) | Wrote and tested a count-up animation. **Not kept** in the final dashboard. | — |

#### Our own changes (not written by Claude)
- Map changes in the Hotel value finder: the Virginia outline and locking the view to Virginia (marked `#####` in `dashboard/app.py`).
- Removing the sidebar and other edits noted in our roadmap document.