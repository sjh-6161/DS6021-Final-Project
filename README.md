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

### Model Selection
`model_selection.ipynb` has the full model selection pipeline. Linear Regression with RFE, Lasso, Ridge, and Elastic Net (0.25, 0.5, and 0.75) models were tested.

The full pipeline was run on the full dataset (`processed.csv`), and the dataset with only facilities that appear in at least 10% of the hotels (`processed_filtered`). Below are summary results from running the model selection code on the two datasets.

#### `processed.csv` (full dataset)
- Best model: Elastic Net (L1 = 0.5), alpha = 0.19307, Avg CV MSE = 1072.602714, total non-zero coefficients: 197
- Lasso models performed much better at lower coefficient counts.
- Lasso with alpha = 1.000000, Avg CV MSE = 1135.379221, total non-zero coefficients: 27 provides a good balance between model complexity and error performance.

Coefficients for selected model:
```
    feature	        coefficient	facility_id	facility
0	intercept	    115.658922	NaN	        NaN
1	stars	        6.115670	NaN	        NaN
2	rating	        10.139381	NaN	        NaN
3	reviewCount	    -7.513152	NaN	        NaN
4	total_facilities11.280179	NaN	        NaN
5	882	            4.428351	882	        Golf cart
6	135	            1.895162	135	        Vending machine - drinks
7	56	            5.600517	56	        Children's playground
8	423	            -1.683901	423	        CCTV in common areas
9	195	            -0.189999	195	        Heated pool
10	514	            -3.556660	514	        Kayaking nearby
11	304	            1.689295	304	        Shuttle service
12	214	            1.162322	214	        Strollers
13	221	            -2.232743	221	        Sun umbrellas
14	623	            -7.342764	623	        Conference center
15	408	            3.949126	408	        Tour/class on local culture
16	990	            0.340373	990	        Annual carbon offsets
17	108	            -1.010031	108	        Non-smoking throughout
18	1803	        7.831278	1803	    Front entrance ramp
19	22	            5.194694	22	        Laundry
20	604	            -2.376287	604	        RV, bus, truck parking
21	847	            -1.339943	847	        LED light bulbs
22	529	            -1.813291	529	        Free breakfast
23	402	            -9.967731	402	        Stand-up comedy
24	149	            1.904169	149	        Adult only
25	916	            -5.162283	916	        Swimming nearby
26	895	            0.562658	895	        Motor boating nearby
27	26	            2.474027	26	        Skiing
```

#### `processed_filtered.csv` (dataset filtered to only facilities that appear at >= 10% of hotels)
- Best model: Elastic Net (L1 = 0.5), alpha = 0.19307, Avg CV MSE = 974.323276, total non-zero coefficients: 103
- Lasso models performed much better at lower coefficient counts.
- Lasso with alpha = 1.000000, Avg CV MSE = 1011.181275, total non-zero coefficients: 21 provides a good balance between model complexity and error performance.

```
    feature	        coefficient	facility_id	facility
0	intercept	    109.525139	NaN	        NaN
1	stars	        5.506757	NaN	        NaN
2	rating	        10.734531	NaN	        NaN
3	reviewCount	    -6.051325	NaN	        NaN
4	total_facilities7.556053	NaN	        NaN
5	135	            3.144400	135	        Vending machine - drinks
6	56	            2.848370	56	        Children's playground
7	51	            5.478334	51	        Safety deposit box
8	62	            -1.827460	62	        Darts
9	109	            -3.331088	109	        Air conditioning
10	424	            3.334590	424	        CCTV outside property
11	117	            -0.734878	117	        Snack bar
12	14	            -3.000715	14	        Garden
13	220	            8.241330	220	        Sun loungers or beach chairs
14	484	            9.105160	484	        Breakfast takeaway containers
15	418	            -1.531744	418	        24-hour security
16	219	            -0.520557	219	        Coffee Shop on site
17	58	            -10.212751	58	        Table tennis
18	30	            3.441290	30	        Casino
19	145	            -3.812570	145	        Minimarket on site
20	19	            0.326766	19	        Fishing
21	462	            2.421991	462	        Physical distancing rules followed
```

The models trained with fewer initial features (the filtered dataset) performed better than running regularization on the full dataset.

### Code

- `events_data.ipynb` - Script for fetching a list of all events in the `seatdata.io` database
- `events_eda.ipynb` - Script for exploring the events data returned from running `events_data.ipynb`
- `hotel_data.ipynb` - Script for fetching hotel price and general information from `api.liteapi.travel`