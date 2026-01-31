# Gift - AI-Powered Gift Recommendation Platform

A modern web application that helps users find the perfect gift using AI-powered recommendations. Built with React (frontend) and FastAPI (backend).

## Features

- **AI Gift Recommendations**: Uses machine learning to suggest personalized gifts based on recipient's interests, relationship, and budget
- **Gift Circle**: Invite friends and family to your circle for better gift suggestions
- **Smart Cart**: Session-based cart that persists during browsing
- **Mock Payment Flow**: Complete checkout experience with multiple payment options
- **Product Images**: Real product images from inventory database

## Tech Stack

- **Frontend**: React 18, React Router, Tailwind CSS
- **Backend**: FastAPI, Python 3.9+
- **AI/ML**: scikit-learn, TF-IDF vectorization
- **Data**: CSV-based inventory and user data

## Project Structure

```
src/
├── frontend.html      # Single-page React application
├── api.py             # FastAPI backend server
├── main.py            # AI recommendation engine (add your model API_key and modle name)
├── sku_info.csv       # Product inventory (256K+ products)
├── Gift_circle.csv    # Accepted gift circle connections
├── invites.csv        # Pending/processed invites
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## Setup

### Prerequisites

- Python 3.9 or higher
- pip (Python package manager)
- Modern web browser

### Installation

1. **Install Python dependencies:**
   ```bash
   cd /Users/naieem/Downloads/src
   pip3 install -r requirements.txt
   ```

2. **Verify the data files exist:**
   - `sku_info.csv` - Product inventory
   - `user_persona.csv` - User preferences (optional)

## Running the Application

You need to run **two servers** - the backend API and the frontend.

### Terminal 1: Start Backend API (Port 8000)

```bash
cd /Users/naieem/Downloads/src
python3 -m uvicorn api:app --host 0.0.0.0 --port 8000
```

### Terminal 2: Start Frontend (Port 3000)

```bash
cd /Users/naieem/Downloads/src
python3 -m http.server 3000
```

### Access the Application

Open your browser and navigate to:
- **Frontend**: http://localhost:3000/frontend.html
- **API Docs**: http://localhost:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Health check |
| `POST` | `/recommend` | Get AI gift recommendations |
| `POST` | `/invite` | Create a new invite |
| `GET` | `/invite/{id}` | Get invite details |
| `POST` | `/invite/{id}/respond` | Accept/reject invite |
| `GET` | `/gift-circle` | Get all connections |
| `GET` | `/gift-circle/{phone}` | Get connections for a user |

### Example: Get Recommendations

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"interest": "cooking", "relationship": "friend", "budget": 2000}'
```

## Application Flow

1. **Landing Page** → User clicks "Explore Collection"
2. **Find Gift Page** → Enter recipient details and interests
3. **Loading Page** → AI processes and finds gifts (~30 seconds)
4. **Cart Page** → Review and modify gift selection
5. **Payment Page** → Select payment method
6. **Thank You Page** → Order confirmation

## Gift Circle Flow

1. Click "Invite" button on any page
2. Enter recipient's name, phone, and relationship
3. Share the generated invite link
4. Recipient opens link, reviews terms, and accepts/rejects
5. Accepted connections appear in "Your Circle" dropdown
6. Data saved to `Gift_circle.csv`

## Configuration

Key settings in `main.py`:

```python
DEFAULT_BUDGET = 2000
HAMPER_MIN_ITEMS = 3
HAMPER_MAX_ITEMS = 5
LLM_CANDIDATE_LIMIT = 80
```

## Stopping the Servers

```bash
# Kill backend (port 8000)
lsof -ti:8000 | xargs kill -9

# Kill frontend (port 3000)
lsof -ti:3000 | xargs kill -9
```

## Troubleshooting

### Port already in use
```bash
lsof -ti:8000 | xargs kill -9
```

### Module not found errors
```bash
pip3 install --user fastapi uvicorn pandas scikit-learn
```

### Images not loading
- Ensure the backend API is running
- Check browser console for CORS errors
- Verify `sku_info.csv` has valid `Image_Link` URLs

## License

This project is for demonstration purposes.
