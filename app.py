import streamlit as st
import pandas as pd
import joblib
from datetime import date

from utils import clean_data, predict_price, get_recommendations


# CONFIG

st.set_page_config(page_title="Airbnb Price Predictor", layout="wide")



# LOAD DATA

@st.cache_data
def load_data():
    df = pd.read_csv("data/listings.csv")
    df = clean_data(df)
    return df

df = load_data()



# LOAD MODEL
model = joblib.load("model/final_pipeline1.pkl")



# HEADER

st.title("🏠 Airbnb Price Predictor")
st.caption("Predict price + get AI-powered recommendations")
st.divider()



def get_min_bedrooms(accommodates):
    return max(1, (accommodates + 1) // 2)


def get_min_bathrooms(accommodates):
    if accommodates <= 4:
        return 1
    elif accommodates <= 8:
        return 2
    elif accommodates <= 12:
        return 3
    else:
        return 4
        




st.markdown("## 🏠 Property Details")
col1, col2, col3, col4 = st.columns(4)

# Guests
with col1:
    accommodates = st.number_input(
        "👥 Guests",
        min_value=1,
        max_value=16,
        value=2,
        step=1
    )

# Bedrooms
with col2:
    min_bedrooms = get_min_bedrooms(accommodates)

    bedrooms = st.number_input(
        "🛏️ Bedrooms",
        min_value=min_bedrooms,
        max_value=accommodates,
        value=min_bedrooms,
        step=1
    )

# Bathrooms
with col3:
    min_bathrooms = get_min_bathrooms(accommodates)

    bathrooms = st.number_input(
    "🚿 Bathrooms",
    min_value=min_bathrooms,
    max_value=max(bedrooms, accommodates),
    value=min_bathrooms,
    step=1
)

# Beds
with col4:
    min_beds = bedrooms

    beds = st.number_input(
        "🛌 Beds",
        min_value=min_beds,
        max_value=accommodates,
        value=min_beds,
        step=1
    )

@st.cache_data
def get_neighbourhood_options(_df, room_type):
    """Neighbourhoods that actually have listings of this room type."""
    opts = sorted(
        _df.loc[_df["room_type_lower"] == room_type.lower(), "neighbourhood_cleansed"]
        .unique().tolist()
    )
    return opts if opts else sorted(_df["neighbourhood_cleansed"].unique().tolist())







# PROPERTY CONFIGURATION



# STEP 5 — Room Type: all types present in data (independent)
room_type = st.selectbox(
    "🏠 Room Type",
    sorted(df["room_type"].unique()),
    help="Type of space being rented."
)

# STEP 6 — Neighbourhood: only areas that have this room type
neighbourhood = st.selectbox(
    "📍 Neighbourhood",
    get_neighbourhood_options(df, room_type),
    help=f"Only neighbourhoods with '{room_type}' listings are shown."
)



# DATE INPUT

st.markdown("### 📅 Stay Duration")

col_in, col_out = st.columns(2)
with col_in:
    check_in = st.date_input("Check-in", date.today())
with col_out:
    check_out = st.date_input("Check-out", date.today())

if check_out <= check_in:
    st.error("Checkout must be after check-in.")
    st.stop()

nights = (check_out - check_in).days
st.write(f"🛏️ Nights: **{nights}**")

# FIX #4 — separate listing minimum_nights from the user's trip length
st.markdown("### 🏷️ Stay Details")

minimum_nights = nights

st.info(f"Selected stay duration: {minimum_nights} nights")
st.write(f"Check-in: {check_in.strftime('%d %b %Y')}")
st.write(f"Check-out: {check_out.strftime('%d %b %Y')}")

# availability_365 — not asked from user; use dataset median as a neutral baseline
availability_365 = int(df["availability_365"].median()) if "availability_365" in df.columns else 180

st.divider()



# PREDICTION

if st.button("🔍 Predict Price"):

    input_data = pd.DataFrame([{
        "accommodates":           accommodates,
        "bathrooms":              bathrooms,
        "bedrooms":               bedrooms,
        "beds":                   beds,
        "availability_365":       availability_365,
        "minimum_nights":         minimum_nights,   # FIX #4 — correct semantic value
        "room_type":              room_type,         # FIX #1 — original casing for model
        "neighbourhood_cleansed": neighbourhood
    }])

    with st.spinner("Predicting price..."):
        price = predict_price(model, input_data)

    st.success(f"💷 Expected Price: £{price:,.0f} / night")
    st.caption("⚠️ Price is an estimate based on historical data.")


    # RECOMMENDATIONS

    filtered, low, high = get_recommendations(df, price, room_type, neighbourhood)

    st.info(f"📊 Similar listings price range: £{low:,.0f} – £{high:,.0f} / night")


    # DISPLAY LISTINGS

    st.markdown("## 🏡 Recommended Stays")
    st.divider()

    cols = st.columns(3)

    for i, row in enumerate(filtered.itertuples()):
        with cols[i % 3]:
            data = row._asdict()

            # FIX #6 — warn in console if name column is missing rather than silently hiding it
            property_name = (
                data.get("name")
                or data.get("listing_name")
                or "Luxury Stay"
            )
            if property_name == "Luxury Stay":
                print(f"[WARN] Row {i}: no 'name' or 'listing_name' column found.")

            img = (
                data.get("picture_url")
                or data.get("image_url")
                or "https://images.unsplash.com/photo-1502672260266-1c1ef2d93688"
            )
            if isinstance(img, list):
                img = img[0]

            st.image(img, use_container_width=True)
            st.markdown(f"### 🏡 {property_name}")
            st.write(f"📍 {str(data.get('neighbourhood_cleansed', '')).title()}")
            st.write(f"🏠 {str(data.get('room_type', '')).title()} • {data.get('bedrooms', '?')} BR")
            st.markdown(f"💷 **£{data.get('price', 0):,.0f} / night**")
            st.markdown("---")
