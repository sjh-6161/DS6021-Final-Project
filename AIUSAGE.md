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
- Insert dashboard AI prompting info / general info here