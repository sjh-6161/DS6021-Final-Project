## DS6021 Final Project - Hotel Rates Prediction

Samuel Harris, Eric Hoerdemann

### Data Sources
- `seatdata.io` - Events data (event name, time, venue, coordinates, etc)
- `api.liteapi.travel` - Historical hotel pricing data (average lowest nightly price), and hotel details (ameneties, coordinates, reviews, etc)
- `unitedstateszipcodes.org` - List of all US zip codes and details about them

### Model

**Structure:** Use hotel priciing data, hotel details, events data, and maybe census bureau population / income details to predict the average lowest nightly price for a hotel.

Uses for model once trained: 
- Hotel value: use residual from model to get a list of better / worse value hotels
- Amenity value: look at the coefficients on the model to determine which amenities contribute (or are at least correlated) the most to higher hotel rates
- Individual hotel analysis: Look at a hotel's stats and point out ways to most efficiently increase the nightly rates they can charge