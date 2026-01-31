import streamlit as st
import pandas as pd
import traceback
from datetime import datetime
from recommender import GiftRecommender

# ---------------- CONFIG ----------------
SKU_PATH = "sku_info.csv"   # ← change path if needed
ERROR_LOG = "gift_errors.log"

# ---------------- ERROR LOG ----------------
def log_error(e, ctx=""):
    with open(ERROR_LOG, "a") as f:
        f.write(f"\n--- {datetime.utcnow()} | {ctx} ---\n")
        traceback.print_exc(file=f)

# ---------------- LOAD INVENTORY ----------------
@st.cache_data
def load_inventory():
    df = pd.read_csv(SKU_PATH)

    df = df.rename(columns={
        "subcategory_name": "sub_category_name",
        "Image_Link": "image_url"
    })

    df["product_mrp"] = 0.0  # price will come from recommender
    return df

inventory_df = load_inventory()

# ---------------- INIT RECOMMENDER ----------------
recommender = GiftRecommender(inventory_df)

# ---------------- UI (API TEST PANEL) ----------------
st.title("🎁 Gift Recommender API")

query = st.text_input("Enter search query (interest + relationship)")
budget = st.number_input("Budget", value=2000)

if st.button("Run Recommender"):
    try:
        # ---------- BUILD PERSONA FROM QUERY ----------
        if isinstance(query, str):
            q_clean = query.strip()
            top_cats = [q_clean] if q_clean else []
            inferred_tags = q_clean.split() if q_clean else []
        else:
            top_cats = []
            inferred_tags = []

        persona = {
            "top_categories": top_cats,
            "top_sub_categories": [],
            "inferred_preference_tags": inferred_tags
        }

        # ---------- CALL MODEL SAFELY ----------
        try:
            # First try persona-style signature
            result = recommender.recommend(persona, budget)
        except TypeError:
            # Fallback if model expects raw query
            result = recommender.recommend(query, budget)

        # ---------- BUILD PRICE LOOKUP ----------
        items_map = {}
        for it in result.get("items", []):
            items_map[it["product_variant_id"]] = it
        for r in result.get("additional_recommendations", []):
            items_map[r["product_variant_id"]] = r

        result["items_map"] = items_map

        st.success("Recommender ran successfully!")
        st.json(result)

    except Exception as e:
        log_error(e, "API_CALL")
        st.error("Recommender failed. Check gift_errors.log")
