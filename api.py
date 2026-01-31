from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import Optional, List
from main import GiftRecommender   # 🔥 your AI engine
import csv
import os
import uuid
from datetime import datetime
from pathlib import Path

# ---------------------------
# FASTAPI SETUP
# ---------------------------
app = FastAPI(title="Gift AI Recommendation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for local dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# FILE PATHS
# ---------------------------
DATA_DIR = Path(__file__).parent.resolve()
GIFT_CIRCLE_CSV = DATA_DIR / "Gift_circle.csv"
INVITES_CSV = DATA_DIR / "invites.csv"

# Initialize CSV files if they don't exist
def init_csv_files():
    if not GIFT_CIRCLE_CSV.exists():
        with open(GIFT_CIRCLE_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['sender_phone', 'recipient_name', 'recipient_phone', 'relationship', 'accepted_at'])
    
    if not INVITES_CSV.exists():
        with open(INVITES_CSV, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['invite_id', 'sender_phone', 'recipient_name', 'recipient_phone', 'relationship', 'status', 'created_at', 'responded_at'])

init_csv_files()

# ---------------------------
# LOAD AI ENGINE ONCE
# ---------------------------
recommender = GiftRecommender()

# ---------------------------
# REQUEST MODELS
# ---------------------------
class RecommendRequest(BaseModel):
    interest: Optional[str] = ""
    relationship: Optional[str] = ""
    phone: Optional[str] = ""
    budget: Optional[float] = 2000

class InviteRequest(BaseModel):
    sender_phone: str
    recipient_name: str
    recipient_phone: str
    relationship: str

class InviteResponse(BaseModel):
    accept: bool


# ---------------------------
# API ENDPOINT
# ---------------------------
@app.post("/recommend")
def recommend_gifts(req: RecommendRequest):
    """
    Called by UI to generate gift recommendations
    """

    # Build a natural query for AI engine
    query_parts = []
    if req.relationship:
        query_parts.append(f"gift for {req.relationship}")
    if req.interest:
        query_parts.append(req.interest)
    query_parts.append(f"budget {int(req.budget)}")

    query = " ".join(query_parts)

    print(f"\n🔍 Incoming Query → {query}")

    # Call your AI engine
    result = recommender.recommend(query)

    # Ensure images exist (fallback safety)
    for item in result.get("items", []):
        item["image_url"] = item.get("image_url") or "https://via.placeholder.com/300x300?text=Gift"

    for item in result.get("additional_recommendations", []):
        item["image_url"] = item.get("image_url") or "https://via.placeholder.com/300x300?text=Gift"

    return {
        "items": result["items"],
        "additional_recommendations": result["additional_recommendations"],
        "total_cost": result["total_cost"],
        "story_theme": result["story_theme"]
    }


# ---------------------------
# INVITE ENDPOINTS
# ---------------------------

@app.post("/invite")
def create_invite(req: InviteRequest):
    """
    Create a new invite and return the invite link
    """
    invite_id = str(uuid.uuid4())[:8]
    created_at = datetime.now().isoformat()
    
    # Save to invites CSV
    with open(INVITES_CSV, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            invite_id,
            req.sender_phone,
            req.recipient_name,
            req.recipient_phone,
            req.relationship,
            'pending',
            created_at,
            ''
        ])
    
    # Generate invite link (in real app, this would be a deep link or SMS)
    invite_link = f"http://localhost:3000/frontend.html#/invite-response/{invite_id}"
    
    print(f"📨 Invite created: {invite_id} for {req.recipient_name} ({req.recipient_phone})")
    
    return {
        "success": True,
        "invite_id": invite_id,
        "invite_link": invite_link,
        "message": f"Invite link generated for {req.recipient_name}"
    }


@app.get("/invite/{invite_id}")
def get_invite(invite_id: str):
    """
    Get invite details by ID
    """
    with open(INVITES_CSV, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['invite_id'] == invite_id:
                return {
                    "invite_id": row['invite_id'],
                    "sender_phone": row['sender_phone'],
                    "recipient_name": row['recipient_name'],
                    "recipient_phone": row['recipient_phone'],
                    "relationship": row['relationship'],
                    "status": row['status'],
                    "created_at": row['created_at']
                }
    
    raise HTTPException(status_code=404, detail="Invite not found")


@app.post("/invite/{invite_id}/respond")
def respond_to_invite(invite_id: str, response: InviteResponse):
    """
    Accept or reject an invite
    """
    # Read all invites
    invites = []
    invite_found = None
    
    with open(INVITES_CSV, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['invite_id'] == invite_id:
                invite_found = row.copy()
                row['status'] = 'accepted' if response.accept else 'rejected'
                row['responded_at'] = datetime.now().isoformat()
            invites.append(row)
    
    if not invite_found:
        raise HTTPException(status_code=404, detail="Invite not found")
    
    if invite_found['status'] != 'pending':
        raise HTTPException(status_code=400, detail="Invite already responded to")
    
    # Update invites CSV
    with open(INVITES_CSV, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['invite_id', 'sender_phone', 'recipient_name', 'recipient_phone', 'relationship', 'status', 'created_at', 'responded_at'])
        writer.writeheader()
        writer.writerows(invites)
    
    # If accepted, add to Gift Circle
    if response.accept:
        with open(GIFT_CIRCLE_CSV, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                invite_found['sender_phone'],
                invite_found['recipient_name'],
                invite_found['recipient_phone'],
                invite_found['relationship'],
                datetime.now().isoformat()
            ])
        print(f"✅ {invite_found['recipient_name']} added to Gift Circle!")
    
    return {
        "success": True,
        "status": 'accepted' if response.accept else 'rejected',
        "message": f"Invite {'accepted' if response.accept else 'rejected'} successfully"
    }


@app.get("/gift-circle/{sender_phone}")
def get_gift_circle(sender_phone: str):
    """
    Get all connections in a user's Gift Circle
    """
    connections = []
    
    if GIFT_CIRCLE_CSV.exists():
        with open(GIFT_CIRCLE_CSV, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get('sender_phone') == sender_phone:
                    connections.append({
                        "name": row['recipient_name'],
                        "phone": row['recipient_phone'],
                        "relationship": row['relationship'],
                        "accepted_at": row.get('accepted_at', '')
                    })
    
    return {"connections": connections}


@app.get("/gift-circle")
def get_all_gift_circle():
    """
    Get all connections in Gift Circle (for demo purposes)
    """
    connections = []
    
    if GIFT_CIRCLE_CSV.exists():
        with open(GIFT_CIRCLE_CSV, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                connections.append({
                    "name": row.get('recipient_name', ''),
                    "phone": row.get('recipient_phone', ''),
                    "relationship": row.get('relationship', ''),
                    "sender_phone": row.get('sender_phone', ''),
                    "accepted_at": row.get('accepted_at', '')
                })
    
    return {"connections": connections}


# ---------------------------
# HEALTH CHECK
# ---------------------------
@app.get("/")
def home():
    return {"status": "Gift AI API running 🚀"}
