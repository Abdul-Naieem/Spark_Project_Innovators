import pandas as pd
import numpy as np
import json
import re
import requests
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    print("WARNING: scikit-learn not available. ML scoring disabled.")

DATA_DIR = Path(__file__).parent.resolve()
PERSONA_CSV = "user_persona_1.csv"
INVENTORY_CSV = "sku_info.csv"
ORDER_HISTORY_CSV = "user_order_details_1.csv"

LLM_CONFIG = {
    "api_key": "", #insert your key
    "model_name": "", #specify model name
    "max_tokens": 4000,
    "temperature": 0.3,
}

DEFAULT_BUDGET = 2000
MIN_BUDGET_RATIO = 0.10
MAX_BUDGET_RATIO = 1.30
HAMPER_MIN_ITEMS = 3
HAMPER_MAX_ITEMS = 5
HAMPER_MIN_CATEGORIES = 3
MIN_PRODUCT_PRICE = 100

BUDGET_PHRASING_TARGETS = {
    "under": {"min": 0.85, "target": 0.95, "max": 1.00},
    "is": {"min": 0.95, "target": 1.00, "max": 1.02},
    "around": {"min": 1.00, "target": 1.04, "max": 1.06},
    "above": {"min": 1.12, "target": 1.15, "max": 1.20},
    "default": {"min": 0.95, "target": 1.02, "max": 1.08},
}

ML_GIFT_APPROPRIATENESS_WEIGHT = 0.60
ML_PERSONA_AFFINITY_WEIGHT = 0.30
ML_PRICE_FIT_WEIGHT = 0.10

LLM_CANDIDATE_LIMIT = 80

GIFT_TYPE_CATEGORIES = {
    "utility": ["Electronics & Appliances", "Kitchen & Dining", "Stationery & Books"],
    "consumable": ["Tea, Coffee & More", "Masala, Dry Fruits & More", "Dates & Seeds", "Sweet Cravings", "Biscuits"],
    "lifestyle": ["Apparel & Lifestyle"],
    "personal": ["Fragrances & Grooming", "Bath & Body"],
    "decorative": ["For the artist in you"],
    "exploratory": ["For the artist in you", "Toys & Sports"],
    "beauty": ["Makeup & Beauty", "Skincare", "Jewellery"],
}

CATEGORY_TO_TYPE = {}
for gtype, cats in GIFT_TYPE_CATEGORIES.items():
    for cat in cats:
        CATEGORY_TO_TYPE[cat] = gtype

RELATIONSHIP_FORBIDDEN_CATEGORIES = {
    "father": ["Jewellery", "Makeup & Beauty", "Skincare", "Bath & Body", "Toys & Sports"],
    "dad": ["Jewellery", "Makeup & Beauty", "Skincare", "Bath & Body", "Toys & Sports"],
    "grandfather": ["Jewellery", "Makeup & Beauty", "Skincare", "Bath & Body", "Toys & Sports"],
    "grandpa": ["Jewellery", "Makeup & Beauty", "Skincare", "Bath & Body", "Toys & Sports"],
    "mother": ["Toys & Sports"],
    "mom": ["Toys & Sports"],
    "grandmother": ["Toys & Sports"],
    "grandma": ["Toys & Sports"],
    "boss": ["Jewellery", "Bath & Body", "Makeup & Beauty", "Apparel & Lifestyle", "Toys & Sports"],
    "colleague": ["Jewellery", "Bath & Body", "Makeup & Beauty", "Apparel & Lifestyle", "Toys & Sports"],
    "client": ["Jewellery", "Bath & Body", "Makeup & Beauty", "Apparel & Lifestyle", "Toys & Sports"],
    "child": ["Fragrances & Grooming", "Jewellery", "Makeup & Beauty"],
    "son": ["Fragrances & Grooming", "Jewellery", "Makeup & Beauty"],
    "daughter": ["Fragrances & Grooming", "Jewellery", "Makeup & Beauty"],
    "girlfriend": ["Toys & Sports"],
    "wife": ["Toys & Sports"],
    "boyfriend": ["Toys & Sports"],
    "husband": ["Toys & Sports"],
}

SEMANTIC_BLOCKLIST = {
    "father": ["teddy", "valentine", "love", "heart", "couple", "romantic", 
               "boyfriend", "girlfriend", "sexy", "sensual", "baby", "kids", 
               "cartoon", "toy", "plush", "anklet", "bangle", "lipstick",
               "women", "girl", "ladies", "feminine", "princess", "doll",
               "women's", "girl's", "saree", "kurti", "lehenga", "mangalsutra"],
    "mother": ["boyfriend", "girlfriend", "sexy", "sensual", "cartoon", "toy",
               "men's", "masculine", "boy", "boys", "shaving", "beard"],
    "boss": ["teddy", "valentine", "love", "heart", "couple", "romantic",
             "sexy", "sensual", "boyfriend", "girlfriend", "baby", "kids",
             "cartoon", "toy", "plush", "personal", "underwear", "lingerie"],
    "child": ["valentine", "romantic", "sexy", "sensual", "alcohol", "wine",
              "beer", "whiskey", "boyfriend", "girlfriend"],
    "girlfriend": ["men's", "mens", "men ", "boy's", "boys", "masculine", 
                   "shaving", "beard", "tie ", "cufflink", "suspender",
                   "brief", "trunk", "boxer", "rakhi", "brother",
                   "baby", "kids", "infant", "toddler", "cartoon",
                   "for men", "for him", "for boys", "for brother"],
    "wife": ["men's", "mens", "men ", "boy's", "boys", "masculine",
             "shaving", "beard", "tie ", "cufflink", "suspender",
             "brief", "trunk", "boxer", "rakhi", "brother",
             "baby", "kids", "infant", "toddler",
             "for men", "for him", "for boys", "for brother"],
    "boyfriend": ["women's", "womens", "women ", "girl's", "girls", "feminine",
                  "saree", "kurti", "lehenga", "bangle", "anklet", "mangalsutra",
                  "lipstick", "mascara", "eyeliner", "nail polish", "bra",
                  "panty", "lingerie", "rakhi", "sister",
                  "baby", "kids", "infant", "toddler", "cartoon",
                  "for women", "for her", "for girls", "for sister"],
    "husband": ["women's", "womens", "women ", "girl's", "girls", "feminine",
                "saree", "kurti", "lehenga", "bangle", "anklet", "mangalsutra",
                "lipstick", "mascara", "eyeliner", "nail polish", "bra",
                "panty", "lingerie", "rakhi", "sister",
                "baby", "kids", "infant", "toddler",
                "for women", "for her", "for girls", "for sister"],
    "sister": ["men's", "mens", "men ", "boy's", "boys", "masculine",
               "shaving", "beard", "tie ", "cufflink", "brief", "trunk", "boxer",
               "baby", "kids", "infant", "toddler",
               "for men", "for him", "for brother", "for boys", "rakhi for brother"],
    "brother": ["women's", "womens", "women ", "girl's", "girls", "feminine",
                "saree", "kurti", "lehenga", "bangle", "anklet", "mangalsutra",
                "lipstick", "mascara", "nail polish", "bra", "panty",
                "baby", "kids", "infant", "toddler",
                "for women", "for her", "for sister", "for girls", "rakhi for sister"],
}

for alias, target in [("dad", "father"), ("mom", "mother"), ("grandpa", "father"),
                      ("grandfather", "father"), ("grandma", "mother"), ("grandmother", "mother"),
                      ("colleague", "boss"), ("coworker", "boss"), ("client", "boss"),
                      ("teacher", "boss"), ("mentor", "boss"), ("son", "child"),
                      ("daughter", "child"), ("nephew", "child"), ("niece", "child")]:
    if target in SEMANTIC_BLOCKLIST and alias not in SEMANTIC_BLOCKLIST:
        SEMANTIC_BLOCKLIST[alias] = SEMANTIC_BLOCKLIST[target]

GIFT_KEYWORDS = {
    "generic": ["gift", "premium", "special", "luxury", "exclusive", "combo", 
                "set", "pack", "hamper", "collection", "assorted", "elegant"],
    "father": ["men", "man", "gentleman", "classic", "professional", "office",
               "wallet", "watch", "pen", "grooming", "perfume", "cologne",
               "formal", "executive", "leather", "sophisticated"],
    "mother": ["women", "elegant", "beautiful", "floral", "fragrance", "skincare",
               "jewellery", "accessories", "scarf", "bag", "wellness"],
    "romantic": ["love", "romantic", "couple", "heart", "valentine", "anniversary",
                 "special", "memorable", "cherish"],
    "professional": ["corporate", "office", "professional", "executive", "premium",
                     "sophisticated", "elegant", "quality"],
}

@dataclass
class GiftContext:
    original_query: str
    budget: float
    relationship: Optional[str]
    occasion: str
    gift_themes: List[str]
    gift_keywords: List[str]
    avoid_keywords: List[str]
    recipient_phone: Optional[str] = None
    inferred_gender: str = "unknown"
    budget_phrasing: str = "default"
    
    @property
    def budget_min(self) -> float:
        targets = BUDGET_PHRASING_TARGETS.get(self.budget_phrasing, BUDGET_PHRASING_TARGETS["default"])
        return self.budget * targets["min"]
    
    @property
    def budget_target(self) -> float:
        targets = BUDGET_PHRASING_TARGETS.get(self.budget_phrasing, BUDGET_PHRASING_TARGETS["default"])
        return self.budget * targets["target"]
    
    @property
    def budget_max(self) -> float:
        targets = BUDGET_PHRASING_TARGETS.get(self.budget_phrasing, BUDGET_PHRASING_TARGETS["default"])
        return self.budget * targets["max"]

@dataclass
class PersonaContext:
    persona_tier: str = "cold"
    top_categories: List[str] = field(default_factory=list)
    top_sub_categories: List[str] = field(default_factory=list)
    preference_tags: List[str] = field(default_factory=list)
    top_products: List[str] = field(default_factory=list)
    total_interactions: int = 0
    total_purchases: int = 0
    persona_summary: str = ""

@dataclass
class ScoredProduct:
    product_variant_id: str
    product_name: str
    category_name: str
    sub_category_name: str
    mrp: float
    image_link: str = ""
    gift_type: str = ""
    gift_appropriateness_score: float = 0.0
    persona_affinity_score: float = 0.0
    price_fit_score: float = 0.0
    combined_score: float = 0.0
    why_selected: str = ""

@dataclass
class GiftHamper:
    items: List[ScoredProduct]
    total_price: float
    reasoning: str

@dataclass
class RecommendationOutput:
    primary_hamper: GiftHamper
    recommended_products: List[ScoredProduct]
    explanations: Dict[str, str]
    metadata: Dict[str, Any]

def load_inventory(path: Path = DATA_DIR) -> pd.DataFrame:
    filepath = path / INVENTORY_CSV
    if not filepath.exists():
        print(f"WARNING: Inventory file not found: {filepath}")
        return pd.DataFrame()
    df = pd.read_csv(filepath)
    df = df.rename(columns={"subcategory_name": "sub_category_name", "Image_Link": "image_link"})
    return df

def load_persona(path: Path = DATA_DIR) -> pd.DataFrame:
    filepath = path / PERSONA_CSV
    if not filepath.exists():
        return pd.DataFrame()
    return pd.read_csv(filepath)

def load_orders(path: Path = DATA_DIR) -> pd.DataFrame:
    filepath = path / ORDER_HISTORY_CSV
    if not filepath.exists():
        return pd.DataFrame()
    return pd.read_csv(filepath)

def get_persona_context(persona_df: pd.DataFrame, phone: str) -> PersonaContext:
    if persona_df.empty:
        return PersonaContext()
    persona_row = persona_df[persona_df["user_phone_number"].astype(str) == str(phone)]
    if persona_row.empty:
        return PersonaContext()
    row = persona_row.iloc[0]
    def safe_json_loads(val, default=[]):
        if pd.isna(val):
            return default
        if isinstance(val, list):
            return val
        try:
            return json.loads(val)
        except:
            return default
    return PersonaContext(
        persona_tier=str(row.get("persona_reliability_tier", "cold")),
        top_categories=safe_json_loads(row.get("top_categories")),
        top_sub_categories=safe_json_loads(row.get("top_sub_categories")),
        preference_tags=safe_json_loads(row.get("inferred_preference_tags")),
        top_products=safe_json_loads(row.get("top_products")),
        total_interactions=int(row.get("total_interactions", 0)),
        total_purchases=int(row.get("total_purchases", 0)),
        persona_summary=str(row.get("persona_summary", ""))
    )

CONTEXT_EXTRACTION_PROMPT = '''Extract gift context from this query.

Query: "{query}"

Return ONLY valid JSON:
{{
  "budget": <number or null>,
  "budget_phrasing": "<under|is|around|above|default>",
  "relationship": "<father|mother|wife|husband|girlfriend|boyfriend|friend|boss|colleague|son|daughter|sister|brother|etc or null>",
  "occasion": "<birthday|anniversary|fathers_day|mothers_day|valentines_day|diwali|christmas|wedding|rakshabandhan|general>",
  "gift_themes": ["<theme1>", "<theme2>", ...],
  "gift_keywords": ["<keyword1>", "<keyword2>", ...],
  "avoid_keywords": ["<keyword1>", "<keyword2>", ...],
  "inferred_gender": "<male|female|unknown>"
}}

BUDGET PHRASING rules:
- "under 500", "below 500", "within 500", "not more than 500" -> "under"
- "is 500", "budget is 500", "500 budget", "my budget is 500" -> "is"  
- "around 500", "about 500", "approximately 500", "roughly 500" -> "around"
- "above 500", "over 500", "more than 500", "at least 500" -> "above"
- If unclear, use "default"

GENDER inference:
- Father, dad, grandfather, brother, son, boyfriend, husband, uncle, nephew -> "male"
- Mother, mom, grandmother, sister, daughter, girlfriend, wife, aunt, niece -> "female"
- Friend, colleague, boss, etc. without gender hints -> "unknown"

Gift themes should capture the EMOTIONAL INTENT.
Gift keywords should capture PRODUCT ATTRIBUTES to look for.
Avoid keywords are things that would be INAPPROPRIATE.
'''

def extract_gift_context_llm(query: str) -> Optional[Dict]:
    prompt = CONTEXT_EXTRACTION_PROMPT.format(query=query)
    try:
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_CONFIG['model_name']}:generateContent",
            headers={"Content-Type": "application/json"},
            params={"key": LLM_CONFIG["api_key"]},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": LLM_CONFIG["temperature"], "maxOutputTokens": 1000}
            },
            timeout=15
        )
        if response.status_code == 200:
            result = response.json()
            text = result["candidates"][0]["content"]["parts"][0]["text"]
            text = text.strip()
            if text.startswith("```"):
                text = re.sub(r'^```json?\s*', '', text)
                text = re.sub(r'\s*```$', '', text)
            return json.loads(text)
    except Exception as e:
        print(f"LLM context extraction error: {e}")
    return None

def detect_budget_phrasing(query: str) -> str:
    query_lower = query.lower()
    if re.search(r'\b(under|below|within|not more than|less than|max|maximum)\b.*\d', query_lower):
        return "under"
    if re.search(r'\b(above|over|more than|at least|minimum|atleast)\b.*\d', query_lower):
        return "above"
    if re.search(r'\b(around|about|approximately|roughly|nearly|close to)\b.*\d', query_lower):
        return "around"
    if re.search(r'\b(budget\s+is|is\s+\d|budget\s*[:=])\b', query_lower):
        return "is"
    if re.search(r'\b\d+\b', query_lower):
        return "is"
    return "default"

def infer_gender_from_relationship(relationship: str) -> str:
    if not relationship:
        return "unknown"
    rel_lower = relationship.lower()
    male_relationships = ["father", "dad", "grandfather", "grandpa", "brother", 
                          "son", "boyfriend", "husband", "uncle", "nephew", "him", "he"]
    female_relationships = ["mother", "mom", "grandmother", "grandma", "sister",
                            "daughter", "girlfriend", "wife", "aunt", "niece", "her", "she"]
    if rel_lower in male_relationships:
        return "male"
    elif rel_lower in female_relationships:
        return "female"
    return "unknown"

def extract_gift_context(query: str, recipient_phone: str = None) -> GiftContext:
    budget_phrasing = detect_budget_phrasing(query)
    llm_result = extract_gift_context_llm(query)
    if llm_result:
        relationship = llm_result.get("relationship")
        llm_phrasing = llm_result.get("budget_phrasing", "default")
        if llm_phrasing == "default":
            llm_phrasing = budget_phrasing
        gender = llm_result.get("inferred_gender", "unknown")
        if gender == "unknown" and relationship:
            gender = infer_gender_from_relationship(relationship)
        return GiftContext(
            original_query=query,
            budget=float(llm_result.get("budget") or DEFAULT_BUDGET),
            relationship=relationship,
            occasion=llm_result.get("occasion", "general"),
            gift_themes=llm_result.get("gift_themes", []),
            gift_keywords=llm_result.get("gift_keywords", []),
            avoid_keywords=llm_result.get("avoid_keywords", []),
            recipient_phone=recipient_phone,
            inferred_gender=gender,
            budget_phrasing=llm_phrasing
        )
    budget_match = re.search(r'₹?\s*(\d+(?:,\d+)?(?:\.\d+)?)', query)
    budget = float(budget_match.group(1).replace(',', '')) if budget_match else DEFAULT_BUDGET
    relationship = None
    for rel in ["father", "dad", "mother", "mom", "wife", "husband", "boss", 
                "friend", "sister", "brother", "son", "daughter", "grandfather",
                "grandmother", "grandpa", "grandma", "colleague", "client",
                "girlfriend", "boyfriend"]:
        if rel in query.lower():
            relationship = rel
            break
    gender = infer_gender_from_relationship(relationship) if relationship else "unknown"
    occasion = "general"
    query_lower = query.lower()
    if "father" in query_lower or "dad" in query_lower:
        occasion = "fathers_day"
    elif "mother" in query_lower or "mom" in query_lower:
        occasion = "mothers_day"
    elif "birthday" in query_lower:
        occasion = "birthday"
    elif "anniversary" in query_lower:
        occasion = "anniversary"
    elif "diwali" in query_lower:
        occasion = "diwali"
    elif "valentine" in query_lower:
        occasion = "valentines_day"
    elif "raksha" in query_lower or "rakhi" in query_lower:
        occasion = "rakshabandhan"
    themes = ["appreciation", "thoughtful"]
    keywords = GIFT_KEYWORDS.get("generic", []).copy()
    if relationship:
        rel_key = relationship.lower()
        if rel_key in ["father", "dad", "grandfather", "grandpa"]:
            themes = ["appreciation", "respect", "gratitude"]
            keywords.extend(GIFT_KEYWORDS.get("father", []))
        elif rel_key in ["mother", "mom", "grandmother", "grandma"]:
            themes = ["love", "appreciation", "care"]
            keywords.extend(GIFT_KEYWORDS.get("mother", []))
        elif rel_key in ["wife", "girlfriend"]:
            themes = ["love", "romance", "special"]
            keywords.extend(GIFT_KEYWORDS.get("romantic", []))
        elif rel_key in ["husband", "boyfriend"]:
            themes = ["love", "romance", "special"]
            keywords.extend(GIFT_KEYWORDS.get("father", []))
        elif rel_key in ["boss", "colleague", "client"]:
            themes = ["professional", "gratitude", "respect"]
            keywords.extend(GIFT_KEYWORDS.get("professional", []))
    avoid = SEMANTIC_BLOCKLIST.get(relationship, []) if relationship else []
    return GiftContext(
        original_query=query,
        budget=budget,
        relationship=relationship,
        occasion=occasion,
        gift_themes=themes,
        gift_keywords=keywords,
        avoid_keywords=avoid,
        recipient_phone=recipient_phone,
        inferred_gender=gender,
        budget_phrasing=budget_phrasing
    )

GENDER_KEYWORDS = {
    "male": {
        "block": ["women's", "womens", "women ", "girl's", "girls ", "ladies", "lady",
                  "feminine", "saree", "kurti", "lehenga", "salwar", "churidar",
                  "bangle", "anklet", "mangalsutra", "sindoor", "bindi",
                  "lipstick", "mascara", "eyeliner", "kajal", "nail polish",
                  "bra", "panty", "lingerie", "maternity",
                  "for women", "for her", "for girls", "for ladies",
                  "women gift", "her gift", "girls gift"],
        "boost": ["men's", "mens", "men ", "gentleman", "masculine",
                  "for men", "for him", "for boys", "his gift"]
    },
    "female": {
        "block": ["men's", "mens", "men ", "boy's", "boys ", "gentleman",
                  "masculine", "shaving", "beard", "aftershave",
                  "tie ", "cufflink", "suspender",
                  "brief", "trunk", "boxer", "jockey",
                  "for men", "for him", "for boys", "for brother",
                  "men gift", "him gift", "boys gift"],
        "boost": ["women's", "womens", "ladies", "feminine", "elegant",
                  "for women", "for her", "for girls", "her gift"]
    }
}

def filter_candidates(inventory_df: pd.DataFrame, gift_context: GiftContext) -> pd.DataFrame:
    budget = gift_context.budget
    relationship = gift_context.relationship
    gender = gift_context.inferred_gender
    candidates = inventory_df.copy()
    initial_count = len(candidates)
    min_price = max(MIN_PRODUCT_PRICE, budget * MIN_BUDGET_RATIO)
    max_price = budget * MAX_BUDGET_RATIO
    candidates = candidates[(candidates["mrp"] >= min_price) & (candidates["mrp"] <= max_price)]
    print(f"  After price filter ({min_price:.0f}-{max_price:.0f}): {len(candidates)}")
    if relationship:
        forbidden = RELATIONSHIP_FORBIDDEN_CATEGORIES.get(relationship.lower(), [])
        if forbidden:
            candidates = candidates[~candidates["category_name"].isin(forbidden)]
            print(f"  After forbidden categories: {len(candidates)}")
    if gender in GENDER_KEYWORDS:
        gender_blocklist = GENDER_KEYWORDS[gender]["block"]
        def passes_gender_filter(row):
            text = f"{row.get('product_name', '')} {row.get('sub_category_name', '')}".lower()
            for keyword in gender_blocklist:
                if keyword.lower() in text:
                    return False
            return True
        candidates = candidates[candidates.apply(passes_gender_filter, axis=1)]
        print(f"  After gender filter ({gender}): {len(candidates)}")
    blocklist = gift_context.avoid_keywords + SEMANTIC_BLOCKLIST.get(relationship or "", [])
    if blocklist:
        def passes_blocklist(row):
            text = f"{row.get('product_name', '')} {row.get('sub_category_name', '')}".lower()
            for keyword in blocklist:
                if keyword.lower() in text:
                    return False
            return True
        candidates = candidates[candidates.apply(passes_blocklist, axis=1)]
        print(f"  After semantic blocklist: {len(candidates)}")
    print(f"  Filtering: {initial_count} -> {len(candidates)} candidates")
    return candidates

def build_gift_profile(gift_context: GiftContext) -> str:
    parts = []
    if gift_context.occasion:
        occasion_text = gift_context.occasion.replace("_", " ")
        parts.extend([occasion_text] * 3)
    if gift_context.relationship:
        parts.append(gift_context.relationship)
        parts.append("gift for " + gift_context.relationship)
    parts.extend(gift_context.gift_themes * 2)
    parts.extend(gift_context.gift_keywords * 2)
    gift_indicators = [
        "gift", "gift set", "gift box", "gift pack", "gift combo",
        "premium", "premium gift", "special", "luxury", "exclusive",
        "combo", "combo pack", "hamper", "collection", "assorted",
        "present", "celebration", "festive", "occasion"
    ]
    parts.extend(gift_indicators * 3)
    if gift_context.relationship and gift_context.relationship.lower() in ["father", "dad", "grandfather", "grandpa"]:
        men_gifts = [
            "watch", "wallet", "pen", "perfume", "cologne", "grooming",
            "grooming kit", "shaving", "tie", "cufflinks", "belt",
            "dry fruits", "dry fruit box", "chocolate", "sweets",
            "gift set", "men", "gentleman", "formal", "executive"
        ]
        parts.extend(men_gifts * 2)
    return " ".join(parts)

def score_gift_appropriateness(candidates: pd.DataFrame, gift_context: GiftContext) -> np.ndarray:
    if candidates.empty:
        return np.zeros(len(candidates))
    scores = np.zeros(len(candidates))
    strong_gift_keywords = [
        "gift", "gift set", "gift box", "gift pack", "hamper",
        "combo", "combo pack", "collection", "assortment", "assorted",
        "premium", "luxury", "exclusive", "special edition",
        "festive", "celebration", "occasion"
    ]
    good_gift_types = [
        "watch", "wallet", "pen", "perfume", "cologne", "fragrance",
        "grooming kit", "grooming set", "shaving kit", 
        "dry fruits", "dry fruit", "almonds", "cashews", "pistachios",
        "chocolate", "chocolates", "ferrero", "lindt",
        "sweets", "mithai", "ladoo",
        "tie", "cufflinks", "belt", "sunglass",
        "diary", "notebook", "planner"
    ]
    bad_keywords = [
        "fan", "exhaust", "heater", "water heater", "immersion",
        "bucket", "mop", "broom", "cleaning", "detergent",
        "raw", "loose", "bulk", "refill",
        "medicine", "tablet", "syrup", "capsule",
        "underwear", "inner", "brief", "trunk",
        "baby", "infant", "toddler", "newborn", "kids toy",
        "nappy", "diaper", "feeding bottle", "pacifier",
        "giggles", "ratna", "ratnas", "fisher price", "toy set",
        "return gift", "kanjak", "kanya", "school", "pencil box",
        "sketch pen", "cello colour", "coloring", "colouring"
    ]
    for idx, (_, row) in enumerate(candidates.iterrows()):
        product_text = f"{row.get('product_name', '')} {row.get('sub_category_name', '')}".lower()
        score = 0.3
        for keyword in strong_gift_keywords:
            if keyword in product_text:
                score += 0.25
                break
        for keyword in good_gift_types:
            if keyword in product_text:
                score += 0.20
                break
        for keyword in bad_keywords:
            if keyword in product_text:
                score -= 0.40
                break
        if "combo" in product_text or "pack" in product_text or "set" in product_text:
            score += 0.10
        scores[idx] = max(0, min(1, score))
    if ML_AVAILABLE:
        try:
            gift_profile = build_gift_profile(gift_context)
            product_texts = (
                candidates["product_name"].fillna("") + " " +
                candidates["sub_category_name"].fillna("") + " " +
                candidates["category_name"].fillna("")
            ).tolist()
            vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english')
            all_texts = [gift_profile] + product_texts
            tfidf_matrix = vectorizer.fit_transform(all_texts)
            tfidf_scores = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:])[0]
            if tfidf_scores.max() > 0:
                tfidf_scores = tfidf_scores / tfidf_scores.max()
            scores = 0.7 * scores + 0.3 * tfidf_scores
        except Exception as e:
            print(f"TF-IDF scoring error: {e}")
    return scores

def score_persona_affinity(candidates: pd.DataFrame, persona_context: PersonaContext) -> np.ndarray:
    scores = np.zeros(len(candidates))
    if not persona_context.top_categories and not persona_context.top_sub_categories:
        return scores
    for idx, (_, row) in enumerate(candidates.iterrows()):
        score = 0.0
        if row.get("category_name") in persona_context.top_categories:
            cat_idx = persona_context.top_categories.index(row["category_name"])
            score += 0.5 * (1.0 - cat_idx / max(len(persona_context.top_categories), 1))
        if row.get("sub_category_name") in persona_context.top_sub_categories:
            subcat_idx = persona_context.top_sub_categories.index(row["sub_category_name"])
            score += 0.3 * (1.0 - subcat_idx / max(len(persona_context.top_sub_categories), 1))
        product_text = f"{row.get('product_name', '')} {row.get('sub_category_name', '')}".lower()
        for tag in persona_context.preference_tags:
            if tag.lower().replace("_", " ") in product_text:
                score += 0.1
        scores[idx] = min(score, 1.0)
    return scores

def score_price_fit(candidates: pd.DataFrame, gift_context: GiftContext) -> np.ndarray:
    budget = gift_context.budget
    ideal_min = budget * 0.20
    ideal_max = budget * 0.50
    prices = candidates["mrp"].values
    scores = np.zeros(len(prices))
    for i, price in enumerate(prices):
        if ideal_min <= price <= ideal_max:
            scores[i] = 1.0
        elif price < ideal_min:
            scores[i] = max(0, price / ideal_min)
        else:
            scores[i] = max(0, 1.0 - (price - ideal_max) / (budget - ideal_max + 1))
    return scores

def score_candidates(candidates: pd.DataFrame, gift_context: GiftContext, persona_context: PersonaContext) -> List[ScoredProduct]:
    print(f"\n{'='*60}")
    print(f"PHASE 3: ML SCORING")
    print(f"{'='*60}")
    if candidates.empty:
        return []
    gift_scores = score_gift_appropriateness(candidates, gift_context)
    persona_scores = score_persona_affinity(candidates, persona_context)
    price_scores = score_price_fit(candidates, gift_context)
    print(f"  Gift appropriateness: min={gift_scores.min():.3f}, max={gift_scores.max():.3f}, mean={gift_scores.mean():.3f}")
    print(f"  Persona affinity: min={persona_scores.min():.3f}, max={persona_scores.max():.3f}, mean={persona_scores.mean():.3f}")
    print(f"  Price fit: min={price_scores.min():.3f}, max={price_scores.max():.3f}, mean={price_scores.mean():.3f}")
    combined_scores = (
        ML_GIFT_APPROPRIATENESS_WEIGHT * gift_scores +
        ML_PERSONA_AFFINITY_WEIGHT * persona_scores +
        ML_PRICE_FIT_WEIGHT * price_scores
    )
    scored_products = []
    for idx, (_, row) in enumerate(candidates.iterrows()):
        category = str(row.get("category_name", ""))
        gift_type = CATEGORY_TO_TYPE.get(category, "general")
        scored_products.append(ScoredProduct(
            product_variant_id=str(row.get("product_variant_id", "")),
            product_name=str(row.get("product_name", "")),
            category_name=category,
            sub_category_name=str(row.get("sub_category_name", "")),
            mrp=float(row.get("mrp", 0)),
            image_link=str(row.get("image_link", "")),
            gift_type=gift_type,
            gift_appropriateness_score=gift_scores[idx],
            persona_affinity_score=persona_scores[idx],
            price_fit_score=price_scores[idx],
            combined_score=combined_scores[idx]
        ))
    scored_products.sort(key=lambda x: x.combined_score, reverse=True)
    print(f"  Top 5 by ML score:")
    for p in scored_products[:5]:
        print(f"    {p.product_name[:50]} | {p.category_name} | ₹{p.mrp:.0f} | score={p.combined_score:.3f}")
    return scored_products

PRODUCT_SELECTION_PROMPT = '''Select gifts for {relationship} on {occasion}.
Budget: Rs {budget} (hamper target Rs {budget_min}-{budget_max})

RULES:
- Hamper: 3-5 items from 3+ categories, include 1 non-consumable
- Individual: 3 low (Rs {low_min}-{low_max}), 4 mid (Rs {mid_min}-{mid_max}), 3 high (Rs {high_min}-{high_max})

GOOD: gift sets, perfumes, watches, wallets, dry fruit boxes, chocolates
BAD: fans, heaters, raw spices, cleaning items

PRODUCTS (use ID for selection):
{product_list}

OUTPUT JSON ONLY:
[HAMPER_START]
hamper_reasoning: why these work together
hamper_ids: id1, id2, id3
[HAMPER_END]
[INDIVIDUAL_START]
low: id1, id2, id3
mid: id1, id2, id3, id4
high: id1, id2, id3
[INDIVIDUAL_END]'''

def format_products_for_llm(products: List[ScoredProduct], limit: int = LLM_CANDIDATE_LIMIT) -> str:
    lines = []
    for i, p in enumerate(products[:limit], 1):
        clean_name = p.product_name[:60].replace('"', "'").replace('\n', ' ').replace('\r', '')
        clean_name = re.sub(r'[^\w\s\-&|,.()\[\]]', '', clean_name)
        lines.append(f"{i}. ID={p.product_variant_id} | {clean_name} | {p.category_name} | Rs {p.mrp:.0f}")
    return "\n".join(lines)

def call_llm_for_product_selection(gift_context: GiftContext, persona_context: PersonaContext, candidates: List[ScoredProduct]) -> Optional[Dict]:
    budget = gift_context.budget
    relationship = gift_context.relationship or "recipient"
    occasion = gift_context.occasion.replace("_", " ")
    prompt = PRODUCT_SELECTION_PROMPT.format(
        occasion=occasion,
        relationship=relationship,
        budget=int(budget),
        budget_min=int(budget * 0.85),
        budget_max=int(budget * 0.95),
        low_min=int(budget * 0.05),
        low_max=int(budget * 0.30),
        mid_min=int(budget * 0.30),
        mid_max=int(budget * 0.70),
        high_min=int(budget * 0.70),
        high_max=int(budget * 1.20),
        product_list=format_products_for_llm(candidates)
    )
    try:
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{LLM_CONFIG['model_name']}:generateContent",
            headers={"Content-Type": "application/json"},
            params={"key": LLM_CONFIG["api_key"]},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": LLM_CONFIG["temperature"], "maxOutputTokens": LLM_CONFIG["max_tokens"]}
            },
            timeout=30
        )
        if response.status_code == 200:
            result_json = response.json()
            text = result_json["candidates"][0]["content"]["parts"][0]["text"]
            text = text.strip()
            parsed = {"hamper_items": [], "individual_items": [], "hamper_reasoning": ""}
            hamper_match = re.search(r'\[HAMPER_START\](.*?)\[HAMPER_END\]', text, re.DOTALL)
            if hamper_match:
                hamper_text = hamper_match.group(1)
                reason_match = re.search(r'hamper_reasoning:\s*(.+?)(?=\n|$)', hamper_text)
                if reason_match:
                    parsed["hamper_reasoning"] = reason_match.group(1).strip()
                ids_match = re.search(r'hamper_ids:\s*(.+?)(?=\n|$)', hamper_text)
                if ids_match:
                    ids_text = ids_match.group(1)
                    uuids = re.findall(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', ids_text, re.I)
                    for uuid in uuids:
                        parsed["hamper_items"].append({"id": uuid, "reason": "LLM selected"})
            indiv_match = re.search(r'\[INDIVIDUAL_START\](.*?)\[INDIVIDUAL_END\]', text, re.DOTALL)
            if indiv_match:
                indiv_text = indiv_match.group(1)
                for tier in ["low", "mid", "high"]:
                    tier_match = re.search(rf'{tier}:\s*(.+?)(?=\n|$)', indiv_text)
                    if tier_match:
                        uuids = re.findall(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', tier_match.group(1), re.I)
                        for uuid in uuids:
                            parsed["individual_items"].append({"id": uuid, "tier": tier, "reason": f"{tier} tier"})
            if not parsed["hamper_items"]:
                try:
                    if text.startswith("```"):
                        text = re.sub(r'^```json?\s*', '', text)
                        text = re.sub(r'\s*```$', '', text)
                    json_result = json.loads(text)
                    return json_result
                except:
                    pass
            if parsed["hamper_items"]:
                return parsed
    except Exception as e:
        print(f"LLM product selection error: {e}")
    return None

def llm_select_products(gift_context: GiftContext, persona_context: PersonaContext, scored_candidates: List[ScoredProduct]) -> Tuple[Optional[List[ScoredProduct]], Optional[List[ScoredProduct]], Optional[str]]:
    print(f"\n{'='*60}")
    print(f"PHASE 4: LLM PRODUCT SELECTION")
    print(f"{'='*60}")
    if not scored_candidates:
        print("  No candidates to select from")
        return None, None, None
    candidate_lookup = {p.product_variant_id: p for p in scored_candidates}
    llm_result = call_llm_for_product_selection(gift_context, persona_context, scored_candidates)
    if not llm_result:
        print("  LLM selection failed")
        return None, None, None
    hamper_items = []
    for item in llm_result.get("hamper_items", []):
        pid = item.get("id", "")
        if pid in candidate_lookup:
            product = candidate_lookup[pid]
            product.why_selected = item.get("reason", "Selected by LLM")
            hamper_items.append(product)
    individual_items = []
    for item in llm_result.get("individual_items", []):
        pid = item.get("id", "")
        if pid in candidate_lookup:
            product = candidate_lookup[pid]
            product.why_selected = f"[{item.get('tier', 'mid').upper()}] {item.get('reason', 'Recommended')}"
            individual_items.append(product)
    reasoning = llm_result.get("hamper_reasoning", "LLM-curated gift selection")
    print(f"  Hamper: {len(hamper_items)} items selected")
    print(f"  Individual: {len(individual_items)} items selected")
    print(f"  Reasoning: {reasoning[:100]}...")
    return hamper_items, individual_items, reasoning

def validate_and_fix_hamper(hamper_items: List[ScoredProduct], candidates: List[ScoredProduct], gift_context: GiftContext) -> Tuple[List[ScoredProduct], str]:
    budget = gift_context.budget
    budget_target = gift_context.budget_target
    budget_min = gift_context.budget_min
    budget_max = gift_context.budget_max
    used_ids = set()
    fixed_items = []
    validation_notes = []
    for item in hamper_items:
        if item.product_variant_id not in used_ids:
            fixed_items.append(item)
            used_ids.add(item.product_variant_id)
    total_price = sum(p.mrp for p in fixed_items)
    categories = set(p.category_name for p in fixed_items)
    has_non_consumable = any(p.gift_type in ["utility", "lifestyle", "personal", "decorative"] for p in fixed_items)
    while len(fixed_items) < HAMPER_MIN_ITEMS and len(candidates) > 0:
        for candidate in candidates:
            if candidate.product_variant_id not in used_ids:
                if total_price + candidate.mrp <= budget_max:
                    fixed_items.append(candidate)
                    used_ids.add(candidate.product_variant_id)
                    total_price += candidate.mrp
                    categories.add(candidate.category_name)
                    validation_notes.append(f"Added {candidate.product_name} to meet minimum items")
                    break
        else:
            break
    if not has_non_consumable:
        for candidate in candidates:
            if candidate.product_variant_id not in used_ids:
                if candidate.gift_type in ["utility", "lifestyle", "personal"]:
                    if total_price + candidate.mrp <= budget_max:
                        fixed_items.append(candidate)
                        used_ids.add(candidate.product_variant_id)
                        total_price += candidate.mrp
                        validation_notes.append(f"Added non-consumable: {candidate.product_name}")
                        break
    while len(categories) < HAMPER_MIN_CATEGORIES and len(fixed_items) < HAMPER_MAX_ITEMS:
        for candidate in candidates:
            if candidate.product_variant_id not in used_ids:
                if candidate.category_name not in categories:
                    if total_price + candidate.mrp <= budget_max:
                        fixed_items.append(candidate)
                        used_ids.add(candidate.product_variant_id)
                        total_price += candidate.mrp
                        categories.add(candidate.category_name)
                        validation_notes.append(f"Added for diversity: {candidate.product_name}")
                        break
        else:
            break
    while total_price < budget_min and len(fixed_items) < HAMPER_MAX_ITEMS:
        for candidate in candidates:
            if candidate.product_variant_id not in used_ids:
                if total_price + candidate.mrp <= budget_max:
                    fixed_items.append(candidate)
                    used_ids.add(candidate.product_variant_id)
                    total_price += candidate.mrp
                    validation_notes.append(f"Added for budget: {candidate.product_name}")
                    break
        else:
            break
    return fixed_items, "; ".join(validation_notes) if validation_notes else "All validations passed"

def validate_and_fix_individual(individual_items: List[ScoredProduct], candidates: List[ScoredProduct], gift_context: GiftContext, exclude_ids: set) -> List[ScoredProduct]:
    budget = gift_context.budget
    low_max = budget * 0.30
    mid_max = budget * 0.70
    used_ids = set(exclude_ids)
    low_items = []
    mid_items = []
    high_items = []
    for item in individual_items:
        if item.product_variant_id in used_ids:
            continue
        used_ids.add(item.product_variant_id)
        if item.mrp <= low_max:
            low_items.append(item)
        elif item.mrp <= mid_max:
            mid_items.append(item)
        else:
            high_items.append(item)
    target_low, target_mid, target_high = 3, 4, 3
    def fill_tier(items, target, price_min, price_max):
        while len(items) < target:
            for candidate in candidates:
                if candidate.product_variant_id not in used_ids:
                    if price_min <= candidate.mrp <= price_max:
                        items.append(candidate)
                        used_ids.add(candidate.product_variant_id)
                        break
            else:
                break
        return items[:target]
    low_items = fill_tier(low_items, target_low, MIN_PRODUCT_PRICE, low_max)
    mid_items = fill_tier(mid_items, target_mid, low_max, mid_max)
    high_items = fill_tier(high_items, target_high, mid_max, budget * 1.20)
    return low_items + mid_items + high_items

def assemble_final_output(hamper_items: List[ScoredProduct], individual_items: List[ScoredProduct], gift_context: GiftContext, hamper_reasoning: str, validation_notes: str) -> RecommendationOutput:
    total_price = sum(p.mrp for p in hamper_items)
    utilization = total_price / gift_context.budget if gift_context.budget > 0 else 0
    hamper = GiftHamper(items=hamper_items, total_price=total_price, reasoning=hamper_reasoning)
    explanations = {
        "gift_context": f"Gift for {gift_context.relationship or 'recipient'} on {gift_context.occasion}. Themes: {', '.join(gift_context.gift_themes[:3])}",
        "ml_scoring": "Products scored by TF-IDF gift appropriateness (60%), persona affinity (30%), price fit (10%)",
        "hamper_selection": hamper_reasoning,
        "validation": validation_notes,
        "budget_utilization": f"₹{total_price:.0f} of ₹{gift_context.budget:.0f} ({utilization*100:.0f}%)"
    }
    metadata = {
        "query": gift_context.original_query,
        "recipient_phone": gift_context.recipient_phone,
        "budget": gift_context.budget,
        "budget_phrasing": gift_context.budget_phrasing,
        "budget_target_range": f"₹{gift_context.budget_min:.0f}-₹{gift_context.budget_max:.0f}",
        "relationship": gift_context.relationship,
        "inferred_gender": gift_context.inferred_gender,
        "occasion": gift_context.occasion,
        "hamper_items": len(hamper_items),
        "individual_items": len(individual_items),
        "categories_in_hamper": len(set(p.category_name for p in hamper_items)),
        "budget_utilization": utilization,
        "pipeline_version": "4.1.0-budget-phrasing"
    }
    return RecommendationOutput(primary_hamper=hamper, recommended_products=individual_items, explanations=explanations, metadata=metadata)

def deterministic_select(candidates: List[ScoredProduct], gift_context: GiftContext) -> Tuple[List[ScoredProduct], List[ScoredProduct], str]:
    print(f"\n{'='*60}")
    print(f"FALLBACK: DETERMINISTIC SELECTION")
    print(f"{'='*60}")
    budget = gift_context.budget
    budget_target = gift_context.budget_target
    budget_min = gift_context.budget_min
    budget_max = gift_context.budget_max
    print(f"  Budget phrasing: '{gift_context.budget_phrasing}' -> target ₹{budget_target:.0f} (range: ₹{budget_min:.0f}-₹{budget_max:.0f})")
    hamper_items = []
    used_ids = set()
    used_categories = set()
    total_price = 0.0
    has_non_consumable = False
    for candidate in candidates:
        if len(hamper_items) >= HAMPER_MAX_ITEMS:
            break
        if total_price >= budget_max:
            break
        if candidate.product_variant_id in used_ids:
            continue
        if total_price + candidate.mrp > budget_max * 1.05:
            continue
        if len(used_categories) < HAMPER_MIN_CATEGORIES and candidate.category_name in used_categories:
            continue
        hamper_items.append(candidate)
        used_ids.add(candidate.product_variant_id)
        used_categories.add(candidate.category_name)
        total_price += candidate.mrp
        if candidate.gift_type in ["utility", "lifestyle", "personal"]:
            has_non_consumable = True
    if total_price < budget_min:
        for candidate in candidates:
            if len(hamper_items) >= HAMPER_MAX_ITEMS:
                break
            if total_price >= budget_target:
                break
            if candidate.product_variant_id in used_ids:
                continue
            if total_price + candidate.mrp <= budget_max:
                hamper_items.append(candidate)
                used_ids.add(candidate.product_variant_id)
                used_categories.add(candidate.category_name)
                total_price += candidate.mrp
    if total_price < budget_min and len(hamper_items) > 0:
        for candidate in candidates:
            if candidate.product_variant_id in used_ids:
                continue
            if total_price >= budget_min:
                break
            sorted_items = sorted(hamper_items, key=lambda x: x.mrp)
            for i, item in enumerate(sorted_items):
                if candidate.mrp > item.mrp:
                    new_total = total_price - item.mrp + candidate.mrp
                    if new_total <= budget_max:
                        other_cats = set(p.category_name for p in hamper_items if p != item)
                        other_cats.add(candidate.category_name)
                        if len(other_cats) >= HAMPER_MIN_CATEGORIES or candidate.category_name == item.category_name:
                            hamper_items.remove(item)
                            used_ids.remove(item.product_variant_id)
                            hamper_items.append(candidate)
                            used_ids.add(candidate.product_variant_id)
                            total_price = new_total
                            break
    individual_items = []
    budget_low_max = budget * 0.30
    budget_mid_max = budget * 0.70
    low_count, mid_count, high_count = 0, 0, 0
    tier_categories = {"low": set(), "mid": set(), "high": set()}
    max_per_category_per_tier = 2
    for candidate in candidates:
        if len(individual_items) >= 10:
            break
        if candidate.product_variant_id in used_ids:
            continue
        price = candidate.mrp
        cat = candidate.category_name
        if price <= budget_low_max:
            tier = "low"
            if low_count >= 3:
                continue
            if tier_categories[tier].get(cat, 0) if isinstance(tier_categories[tier], dict) else list(tier_categories[tier]).count(cat) >= max_per_category_per_tier:
                continue
            low_count += 1
        elif budget_low_max < price <= budget_mid_max:
            tier = "mid"
            if mid_count >= 4:
                continue
            mid_count += 1
        elif price > budget_mid_max:
            tier = "high"
            if high_count >= 3:
                continue
            high_count += 1
        else:
            continue
        individual_items.append(candidate)
        used_ids.add(candidate.product_variant_id)
        tier_categories[tier].add(cat)
    reasoning = f"Deterministic selection: {len(hamper_items)} items, {len(used_categories)} categories, ₹{total_price:.0f}"
    print(f"  Hamper: {len(hamper_items)} items, ₹{total_price:.0f}")
    print(f"  Individual: {len(individual_items)} items")
    return hamper_items, individual_items, reasoning

def recommend_gifts(query: str, recipient_phone: str, persona_df: pd.DataFrame, inventory_df: pd.DataFrame, order_df: pd.DataFrame) -> RecommendationOutput:
    start_time = datetime.now()
    print("=" * 70)
    print("GIFT RECOMMENDATION ENGINE V4.0 (LLM-FIRST)")
    print("=" * 70)
    print(f"Query: {query}")
    print(f"Recipient: {recipient_phone}")
    print(f"\n{'='*60}")
    print(f"PHASE 1: CONTEXT EXTRACTION")
    print(f"{'='*60}")
    gift_context = extract_gift_context(query, recipient_phone)
    persona_context = get_persona_context(persona_df, recipient_phone)
    print(f"  Budget: ₹{gift_context.budget} (phrasing: '{gift_context.budget_phrasing}')")
    print(f"  Target range: ₹{gift_context.budget_min:.0f} - ₹{gift_context.budget_max:.0f}")
    print(f"  Relationship: {gift_context.relationship}")
    print(f"  Gender: {gift_context.inferred_gender}")
    print(f"  Occasion: {gift_context.occasion}")
    print(f"  Themes: {gift_context.gift_themes}")
    print(f"  Keywords: {gift_context.gift_keywords[:5]}...")
    print(f"  Persona tier: {persona_context.persona_tier}")
    print(f"\n{'='*60}")
    print(f"PHASE 2: CANDIDATE FILTERING")
    print(f"{'='*60}")
    candidates_df = filter_candidates(inventory_df, gift_context)
    if candidates_df.empty:
        print("  ERROR: No candidates after filtering!")
        return RecommendationOutput(
            primary_hamper=GiftHamper(items=[], total_price=0, reasoning="No products found"),
            recommended_products=[],
            explanations={"error": "No products matched the criteria"},
            metadata={"error": True}
        )
    scored_candidates = score_candidates(candidates_df, gift_context, persona_context)
    hamper_items, individual_items, reasoning = llm_select_products(gift_context, persona_context, scored_candidates)
    if hamper_items is None or len(hamper_items) < HAMPER_MIN_ITEMS:
        hamper_items, individual_items, reasoning = deterministic_select(scored_candidates, gift_context)
    print(f"\n{'='*60}")
    print(f"PHASE 5: VALIDATION & ASSEMBLY")
    print(f"{'='*60}")
    hamper_items, validation_notes = validate_and_fix_hamper(hamper_items, scored_candidates, gift_context)
    hamper_ids = set(p.product_variant_id for p in hamper_items)
    individual_items = validate_and_fix_individual(individual_items or [], scored_candidates, gift_context, hamper_ids)
    output = assemble_final_output(hamper_items, individual_items, gift_context, reasoning, validation_notes)
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    output.metadata["processing_time_seconds"] = duration
    output.metadata["timestamp"] = end_time.isoformat()
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"  Hamper: {len(hamper_items)} items, ₹{output.primary_hamper.total_price:.0f}")
    print(f"  Budget utilization: {output.metadata['budget_utilization']*100:.0f}%")
    print(f"  Categories: {output.metadata['categories_in_hamper']}")
    print(f"  Individual: {len(individual_items)} items")
    print(f"  Time: {duration:.2f}s")
    return output

def print_recommendation(output: RecommendationOutput):
    print("\n" + "=" * 70)
    print("GIFT RECOMMENDATION OUTPUT")
    print("=" * 70)
    print("\nPRIMARY HAMPER")
    print("-" * 40)
    for item in output.primary_hamper.items:
        print(f"  [{item.gift_type.upper()}] {item.product_name}")
        print(f"    {item.category_name} | ₹{item.mrp}")
        if item.why_selected:
            print(f"    Why: {item.why_selected[:80]}")
    print(f"\n  TOTAL: ₹{output.primary_hamper.total_price:.0f}")
    print(f"  REASONING: {output.primary_hamper.reasoning}")
    print("\nINDIVIDUAL RECOMMENDATIONS")
    print("-" * 40)
    for i, item in enumerate(output.recommended_products, 1):
        print(f"  {i}. [{item.gift_type.upper()}] {item.product_name}")
        print(f"     {item.category_name} | ₹{item.mrp}")
    print("\nEXPLANATIONS")
    print("-" * 40)
    for key, value in output.explanations.items():
        print(f"  {key}: {value}")

def interactive_mode():
    print("=" * 70)
    print("GIFT RECOMMENDATION ENGINE V4.0 - LLM-FIRST ARCHITECTURE")
    print("=" * 70)
    print(f"\nData directory: {DATA_DIR}")
    if ML_AVAILABLE:
        print("ML scoring: ENABLED (scikit-learn available)")
    else:
        print("ML scoring: DISABLED (install scikit-learn for better results)")
    print("\nLoading data...")
    inventory_df = load_inventory()
    persona_df = load_persona()
    order_df = load_orders()
    if inventory_df.empty:
        print(f"\nERROR: No inventory data found at {DATA_DIR / INVENTORY_CSV}")
        return
    print(f"Loaded: {len(inventory_df)} products")
    while True:
        print("\n" + "-" * 40)
        query = input("Enter gift query (or 'quit'): ").strip()
        if query.lower() in ["quit", "exit", "q"]:
            break
        phone = input("Recipient phone (or press Enter for default): ").strip() or "9999999999"
        try:
            output = recommend_gifts(
                query=query,
                recipient_phone=phone,
                persona_df=persona_df,
                inventory_df=inventory_df,
                order_df=order_df
            )
            print_recommendation(output)
        except Exception as e:
            import traceback
            print(f"Error: {e}")
            traceback.print_exc()


class GiftRecommender:
    """Wrapper class for API integration"""
    def __init__(self, inventory_df: pd.DataFrame = None):
        self.inventory_df = inventory_df if inventory_df is not None else load_inventory()
        self.persona_df = load_persona()
        self.order_df = load_orders()
    
    def recommend(self, persona_or_query, budget: float = DEFAULT_BUDGET):
        """
        Accepts either:
        - persona_or_query as dict with keys: top_categories, top_sub_categories, inferred_preference_tags
        - persona_or_query as string query
        
        Returns dict with: items, additional_recommendations, total_cost, story_theme
        """
        # Determine if input is persona dict or query string
        if isinstance(persona_or_query, dict):
            # Build query from persona for context extraction
            categories = persona_or_query.get('top_categories', [])
            tags = persona_or_query.get('inferred_preference_tags', [])
            query = ' '.join(categories + tags) if (categories or tags) else "gift"
        else:
            query = str(persona_or_query)
        
        # For phone-based personalization (if available in future)
        phone = persona_or_query.get('phone', '') if isinstance(persona_or_query, dict) else ''
        
        try:
            output = recommend_gifts(
                query=query,
                recipient_phone=phone,
                persona_df=self.persona_df,
                inventory_df=self.inventory_df,
                order_df=self.order_df
            )
            
            # Format output for API
            hamper_items = [
                {
                    'product_variant_id': item.product_variant_id,
                    'product_name': item.product_name,
                    'category': item.category_name,
                    'sub_category_name': item.sub_category_name,
                    'price': item.mrp,
                    'image_url': item.image_link
                }
                for item in output.primary_hamper.items
            ]
            
            additional_items = [
                {
                    'product_variant_id': item.product_variant_id,
                    'product_name': item.product_name,
                    'category': item.category_name,
                    'sub_category_name': item.sub_category_name,
                    'price': item.mrp,
                    'image_url': item.image_link
                }
                for item in output.recommended_products
            ]
            
            return {
                'items': hamper_items,
                'additional_recommendations': additional_items,
                'total_cost': output.primary_hamper.total_price,
                'story_theme': output.primary_hamper.reasoning
            }
        except Exception as e:
            print(f"Recommendation error: {e}")
            import traceback
            traceback.print_exc()
            # Return empty fallback
            return {
                'items': [],
                'additional_recommendations': [],
                'total_cost': 0,
                'story_theme': 'Unable to generate recommendations'
            }


if __name__ == "__main__":
    interactive_mode()