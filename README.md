## DS6021 Final Project - Hotel Rates Prediction

Samuel Harris, Eric Hoerdemann

Deployed Dashboard: https://ds6021-final-project-mflzarrkj2utvyqosa8i86.streamlit.app/

Dashboard code can be found in the `dashboard` subdirectory

`.env.example` - example .env file containing the names of the variables 

`AIUSAGE.md` contains information about AI usage for the project.

`DS6021 Presentation.pdf` - In class presentation

### Data Sources
- `seatdata.io` - Events data (event name, time, venue, coordinates, etc) (`events.csv`)
- `api.liteapi.travel` - Historical hotel pricing data (average lowest nightly price), and hotel details (ameneties, coordinates, reviews, etc) (`Hotels.csv` and `Virginia-2025-Prices.csv`)
- `unitedstateszipcodes.org` - List of all US zip codes and details about them (`zip_code_database.csv`)

### Model

**Structure:** Use hotel pricing data, hotel details, and events data to predict the average lowest nightly price for a hotel.

Uses for model once trained: 
- Hotel value: use residual from model to get a list of better / worse value hotels (i.e. if the model predicts a higher price than the hotel's actual price, that hotel is a better value)
- Amenity value: look at the coefficients on the model to determine which amenities contribute (or are at least correlated) the most to higher hotel rates
- Individual hotel analysis: Look at a hotel's stats and point out ways to most efficiently increase the nightly rates they can charge

Model interpretability is important, so we chose to use a linear model. A polynomial or spline model may have produced a better fit, but the coefficients would have been less intuitive to interpret.

### Model Selection
`model_selection.ipynb` has the full model selection pipeline. Linear Regression with RFE, Lasso, Ridge, and Elastic Net (0.25, 0.5, and 0.75) models were tested.

The full pipeline was run on the full dataset (`processed.csv`), and the dataset with only facilities that appear in at least 10% of the hotels (`processed_filtered`). Below are summary results from running the model selection code on the two datasets.

`experiments.csv` contains the full results from all of the tests run

#### `processed.csv` (full dataset)
- Best model: Elastic Net (L1 = 0.25), alpha = 0.13895, Avg CV MSE = 882.023646, total non-zero coefficients: 291
- Lasso models performed much better at lower coefficient counts.
- Lasso with alpha = 0.719686, Avg CV MSE = 916.892507, total non-zero coefficients: 31 provides a good balance between model complexity and error performance.

#### `processed_filtered.csv` (dataset filtered to only facilities that appear at >= 10% of hotels)
- Best model: Ridge, alpha = 0.19307, Avg CV MSE = 891.809309, total non-zero coefficients: 98
- Lasso models performed much better at lower coefficient counts.
- Lasso with alpha = 0.719686, Avg CV MSE = 915.868803, total non-zero coefficients: 31 provides a good balance between model complexity and error performance.

The models trained with more initial features (the full features dataset) performed roughly the same as the models trained on the filtered features dataset. The full dataset was used for the selected model, to provide more information if possible.

### Code

- `events_data.ipynb` - Script for fetching a list of all events in the `seatdata.io` database
- `events_eda.ipynb` - Script for exploring the events data returned from running `events_data.ipynb`
- `hotel_data.ipynb` - Script for fetching hotel price and general information from `api.liteapi.travel`
- `hotel_eda.ipynb` - Script for exploring the hotels data saved from running `hotel_data.ipynb`
- `facility_ids.ipynb` - Script for getting a csv mapping facility ids to facility names
- `dataset_prep` - Script for combining the raw data files retrieved from APIs into a workable dataset ready for modelling.
- `model_selection.ipynb` - Model selection / model testing pipeline. Uses processed data from `dataset_prep.ipynb`
