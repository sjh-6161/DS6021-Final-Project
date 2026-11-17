## DS6021 Final Project - Hotel Rates Prediction

Samuel Harris, Eric Hoerdemann

### Data Sources
- `seatdata.io` - Events data (event name, time, venue, coordinates, etc) (`events.csv`)
- `api.liteapi.travel` - Historical hotel pricing data (average lowest nightly price), and hotel details (ameneties, coordinates, reviews, etc) (`Hotels.csv` and `Virginia-2025-Prices.csv`)
- `unitedstateszipcodes.org` - List of all US zip codes and details about them (`zip_code_database.csv`)

### Model

**Structure:** Use hotel priciing data, hotel details, events data, and maybe census bureau population / income details to predict the average lowest nightly price for a hotel.

Uses for model once trained: 
- Hotel value: use residual from model to get a list of better / worse value hotels (i.e. if the model predicts a higher price than the hotel's actual price, that hotel is a better value)
- Amenity value: look at the coefficients on the model to determine which amenities contribute (or are at least correlated) the most to higher hotel rates
- Individual hotel analysis: Look at a hotel's stats and point out ways to most efficiently increase the nightly rates they can charge

### Code

- `events_data.ipynb` - Script for fetching a list of all events in the `seatdata.io` database
- `events_eda.ipynb` - Script for exploring the events data returned from running `events_data.ipynb`
- `hotel_data.ipynb` - Script for fetching hotel price and general information from `api.liteapi.travel`