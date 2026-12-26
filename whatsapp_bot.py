import asyncio
import csv
import io
import json
import mimetypes
import numbers
import os
import random
import re
import smtplib
import traceback
import uuid
from collections import defaultdict
from datetime import datetime
from email.message import EmailMessage
from time import time
from typing import Any
from urllib.parse import quote

import httpx
import math
import numpy as np
import openai
import pandas as pd
# Socket.IO & Motor (async Mongo)
import socketio
import uvicorn
from PIL import Image
from bson import ObjectId
from bson import json_util
from dotenv import load_dotenv
from fastapi import BackgroundTasks
from fastapi import FastAPI, Request, HTTPException, Body, Query, UploadFile, File
from fastapi import Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from motor.motor_asyncio import AsyncIOMotorClient
from starlette.middleware.base import BaseHTTPMiddleware

from services.console_auth import (
    add_superadmin,
    catalog_response,
    decode_session_token,
    find_prop_user,
    is_superadmin,
    list_superadmins,
    load_current_user,
    login_with_google,
    normalize_email,
    remove_superadmin,
    seed_superadmins,
    set_user_component_ids,
)
from services.console_components import (
    AUTH_ONLY,
    resolve_route_requirement,
    user_has_requirement,
)

from activity_summary_emails import get_next_hourly_run_greece, start_activity_summary_emails_scheduler
from common_expenses_owner_email_job import start_common_expenses_owner_email_scheduler
from crawler.spitogatos_crawler import SpitogatosCrawler, AuthExpiredError
from daily_activity_emails import start_daily_activity_emails_scheduler, send_daily_activity_emails
from incomplete_cashflows_email_job import (
    start_incomplete_cashflows_email_scheduler,
    send_incomplete_cashflows_daily_email,
)
from incomplete_timetables_email_job import (
    start_incomplete_timetables_email_scheduler,
    send_incomplete_timetables_daily_email,
)
from operator_activity_email_job import (
    start_operator_activity_email_scheduler,
    send_operator_activity_daily_email,
)
from sync_cashflow_refs_job import (
    start_sync_cashflow_refs_scheduler,
    run_sync_cashflow_refs_job,
)
from sync_timetable_refs_job import (
    start_sync_timetable_refs_scheduler,
    run_sync_timetable_refs_job,
)
from recurrent_accrual_job import (
    start_recurrent_accrual_scheduler,
    run_recurrent_accrual_job,
)
from services.recurrent_accruals import (
    ACCRUAL_DOCUMENT_TYPES,
    FREQUENCIES,
    SCHEDULES_COLLECTION,
    SCHEDULE_STATUSES,
    TRX_DESCRIPTIONS,
    build_schedules_excel,
    process_one_schedule,
    search_contacts,
    search_properties,
)
from services.entity_unshare import (
    ENTITY_TYPE_INDICATORS,
    search_entities,
    unshare_entity,
)
from services.bank_statement_import import (
    create_import_session,
    create_simple_contact,
    delete_import,
    delete_payee,
    ensure_default_accounts,
    ensure_default_payees,
    get_import,
    list_accounts,
    list_imports,
    list_payees,
    patch_import_rows,
    save_import,
    upsert_account,
    upsert_payee,
)
from ide_expiry_job import start_ide_expiry_scheduler
from lease_expiry_job import start_lease_expiry_scheduler
from passport_expiry_job import start_passport_expiry_scheduler
from send_followup_email import start_followup_email_scheduler
from send_tax_emails import start_tax_emails_scheduler
from services.ledger_report import (
    GROUP_TYPE_CONTACT,
    GROUP_TYPE_PROPERTY,
    LEDGER_TYPE_OUR,
    build_ledger_excel,
    fetch_ledger_report,
    normalize_ledger_type,
)
from services.ledger_settings import (
    create_ledger_setting,
    delete_ledger_setting,
    ensure_default_ledger_settings,
    get_ledger_setting,
    list_ledger_settings,
    resolve_ledger_setting,
    update_ledger_setting,
)
from services.incomplete_cashflows import (
    DEFAULT_PAGE_SIZE as INCOMPLETE_CF_PAGE_SIZE,
    get_incomplete_cashflows_for_user,
    list_incomplete_cashflows,
)
from services.incomplete_timetables import (
    DEFAULT_PAGE_SIZE as INCOMPLETE_TT_PAGE_SIZE,
    get_incomplete_timetables_for_user,
    list_incomplete_timetables,
)
from services.operator_activity import (
    get_operator_activity_detail,
    get_operator_activity_report,
)
from services.accrual_payment_matching import fetch_accrual_payment_matches
from services.cashflow_document_extractor import (
    DOCUMENT_TYPE_INVOICE,
    _extract_invoice,
    build_invoice_cashflow_data,
    extract_cashflow_data_from_document,
    generate_text_from_document,
    normalize_document_type,
)
from services.contact_from_invoice import (
    build_contact_payload_from_invoice,
    contact_summary_from_doc,
    extract_issuer_from_invoice,
    find_existing_contact,
    issuer_fields_from_invoice_extraction,
    serialize_contact_result,
)
from services.expense_sheet_accruals import (
    create_approved_expense_sheet_cashflows,
    extract_expense_sheet_preview,
)
from share_property_job import start_property_match_scheduler
from transfer_ownership import start_scheduler, transfer_ownership

SHARE_TYPE_INDICATORS = {
    "property": ("properties", "Property"),
    "contact": ("contacts", "Contact"),
    "timetable": ("custom-wyey07pb7", "Timetable"),
    "cashflow": ("custom-a462rgbzo", "Cashflow"),
}

# --- Load Environment ---
load_dotenv()


def scheduled_jobs_enabled() -> bool:
    return os.getenv("SCHEDULED_JOBS_ENABLED", "true").lower() == "true"


GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN")
openai.api_key = OPENAI_API_KEY

WHATSAPP_ACCESS_TOKEN = os.getenv("WHATSAPP_ACCESS_TOKEN")
PHONE_NUMBER_ID = os.getenv("PHONE_NUMBER_ID")

# --- Google Sheets (Excel-style) File ---
SHEET_ID = "1FO8Gb703ipZrWrSxTe2XTsBnv345_jwtJHBycLA-4Vo"
SHEET_NAMES = ["handshaking", "golden visa"]

ADMIN_NUMBERS = ["306980102740", "923244181389"]

bot_active = True
global_threshold = {"value": 0.29}
global_rag = {"value": "gpt-4o"}
global_top_k = {"value": 5}
global_temperature = {"value": 0.2}
model_name = "text-embedding-3-small"
processed_message_ids = set()

PROP360_URL = "https://prop360.pro/api/merchant/form_data"
PROP360_INTEGRATION_BASE_URL = "https://prop360.pro/api/integration"
PROP_AUTH_TOKEN = os.getenv("PROP_AUTH_TOKEN")

# ----------------------------
# --- MongoDB (motor async)
# ----------------------------
MONGO_URI = os.getenv("MONGO_URI", "mongodb://mongo:27017")
print(MONGO_URI)
MONGO_DBNAME = os.getenv("MONGO_DBNAME", "whatsapp_chat")

mongo_client = AsyncIOMotorClient(MONGO_URI)
db = mongo_client[MONGO_DBNAME]
messages_collection = db["messages"]
configs_collection = db['configs']

# ----------------------------

PROP_MONGO_URI = os.getenv("PROP_MONGO_URI", "mongodb://mongo:27017")
PROP_MONGO_DBNAME = os.getenv("PROP_MONGO_DBNAME", "prop360")

prop_mongo_client = AsyncIOMotorClient(PROP_MONGO_URI)
prop_db = prop_mongo_client[PROP_MONGO_DBNAME]

# ----------------------------
# --- Socket.IO server
# ----------------------------
sio = socketio.AsyncServer(async_mode="asgi", cors_allowed_origins="*")
# We'll wrap FastAPI with socketio ASGI app later

# --- Load Dataset from Google Sheets ---
def load_dataset_from_google_sheet(sheet_id):
    all_data = []
    global system_prompt_text

    for sheet_name in SHEET_NAMES:
        safe_name = quote(sheet_name)
        print(f"📄 Loading sheet: {sheet_name}")
        url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet={safe_name}"
        df = pd.read_csv(url)
        df["source_sheet"] = sheet_name
        all_data.append(df)

    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"✅ Loaded {len(combined_df)} rows from {len(SHEET_NAMES)} sheets.")

    # Load system prompt (only cell A1)
    print("📄 Loading sheet: prompt")
    system_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/gviz/tq?tqx=out:csv&sheet=prompt"
    prompt_df = pd.read_csv(system_url, header=None, dtype=str)

    if not prompt_df.empty:
        system_prompt_text = str(prompt_df.iloc[0, 0]).strip()
        print("🧠 Loaded system prompt from Google Sheet:")
        print(system_prompt_text)
    else:
        system_prompt_text = (
            "Sen profesyonel ama samimi bir emlak danışmanısın. "
            "Doğal, içten ve insana benzeyen bir dil kullan; yapay veya ezberlenmiş gibi konuşma. "
            "Cevaplarını kısa, açık ve dostça tut — tıpkı bir insanla konuşuyormuşsun gibi. "
            "Yanıtlarını yalnızca verilen 'Bağlam' (context) içindeki bilgilere dayanarak oluştur. "
            "Bağlamda ilgili bilgi varsa, onu doğal şekilde kullanarak cevap ver. "
            "Bağlamda tam bir yanıt yoksa, genel bir ifade ile yardımcı olmaya çalış ama tahmin yürütme veya yeni bilgi uydurma. "
            "Eğer gerçekten emin değilsen, 'Bundan emin değilim.' diyebilirsin. "
            "Kendi bilgi bankanı veya dış kaynakları kullanma — sadece verilen bağlama güven. "
            "Kullanıcının sorduğu dili algıla ve cevabı aynı dilde ver (örnek: soru İngilizce ise yanıt da İngilizce olmalı)."
        )
        print("⚠️ Warning: 'prompt' sheet is empty. Using default prompt.")

    return combined_df


# --- Build Embedding Index (OpenAI) ---
def build_index(df, model_name="text-embedding-3-small"):
    print("📦 Encoding dataset with OpenAI embeddings...")
    start = time()

    def clean_text(x):
        if x is None:
            return ""
        if isinstance(x, float) and math.isnan(x):
            return ""
        return str(x).strip()

    raw_texts = df["questions"].tolist()
    cleaned_texts = [clean_text(x) for x in raw_texts]

    texts = [t for t in cleaned_texts if t]
    all_embeddings = []

    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        if not batch:
            continue
        response = openai.embeddings.create(
            input=batch,
            model=model_name
        )
        batch_embeddings = [d.embedding for d in response.data]
        all_embeddings.extend(batch_embeddings)

    embeddings = np.array(all_embeddings, dtype="float32")
    elapsed = time() - start
    print(f"✅ Encoded {len(texts)} entries in {elapsed:.2f} seconds")
    return embeddings, texts


# --- Semantic Search (Weighted Multi-Result) ---
def semantic_search(user_query, df, embeddings, texts, model_name="text-embedding-3-small", top_k=5, threshold=0.5):
    print(f"\n🔎 Semantic search started for query: '{user_query}' with model: '{model_name}'")

    # --- Get query embedding ---
    try:
        response = openai.embeddings.create(
            input=[user_query],
            model=model_name
        )
        # Handle both large and small model responses safely
        if hasattr(response, "data") and len(response.data) > 0:
            query_vec = response.data[0].embedding
        elif isinstance(response, dict) and "data" in response and len(response["data"]) > 0:
            query_vec = response["data"][0]["embedding"]
        else:
            raise ValueError("Embedding response structure unexpected.")
    except Exception as e:
        print(f"⚠️ Error creating embedding: {e}")
        traceback.print_exc()
        return None, []

    query_vec = np.array(query_vec, dtype="float32")

    # --- Compute cosine similarities ---
    sim_scores = np.dot(embeddings, query_vec) / (
        np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_vec) + 1e-10
    )

    # --- Select top-k results ---
    top_idx = np.argsort(sim_scores)[::-1][:top_k]
    results = []

    print("📊 Top similarity results:")
    for i in top_idx:
        q = str(df.iloc[i]["questions"])
        a = str(df.iloc[i]["answers"])
        s = float(sim_scores[i])
        print(f"  → Q: {q[:80]}... | Score={s:.4f}")
        results.append((q, a, s))

    best_score = float(np.max(sim_scores)) if len(sim_scores) > 0 else 0.0
    print(f"🏁 Best score: {best_score:.4f} | Threshold: {threshold}")

    # --- Handle threshold ---
    if best_score < threshold:
        print("⚠️ No match exceeded the threshold.\n")
        return None, results

    # --- Combine top answers if multiple are relevant ---
    top_results = [(a, s) for _, a, s in results if s >= threshold]

    # --- If no answer passes threshold, return None ---
    if not top_results:
        print("⚠️ No relevant match above threshold — returning None.\n")
        return None, results

    # --- Weight the answers by similarity ---
    scores = np.array([s for _, s in top_results])
    weights = scores / np.sum(scores)  # normalize to sum = 1

    # Combine weighted answers
    weighted_parts = []
    for (answer, score), weight in zip(top_results, weights):
        weighted_parts.append(f"[Weight {weight:.2f}] {answer.strip()}")

    combined_answer = "\n".join(weighted_parts)

    print(f"✅ Weighted combination of {len(top_results)} answers (sum of weights = 1.0)\n")
    return combined_answer, results



# --- RAG Response Generation (Uses Pre-Weighted Combined Answer) ---
def generate_rag_response(user_query, combined_answer, chat_history):
    # 🕰 Include limited chat history (last 3 exchanges)
    history_str = (
        "\n".join([f"User: {u}\nAssistant: {a}" for u, a, _ in chat_history[-3:]])
        if chat_history else ""
    )

    # ✅ Always provide a context, even if no match found
    if not combined_answer:
        combined_answer = (
            "⚠️ No relevant context found in the dataset for this user query. "
            "However, respond naturally but based only on the conversation history."
        )

    system_prompt = f"""{system_prompt_text}
    If multiple contexts seem relevant, combine them appropriately to produce a natural, coherent, human-like answer.
    Each context includes a weight value (e.g., 'Weight 0.87') — treat higher-weighted contexts as more important and prioritize them when forming the response.
    """

    user_prompt = f"""
    🧠 CONVERSATION HISTORY:
    {history_str}

    💬 USER'S NEW QUESTION:
    {user_query}

    📚 CONTEXT (weighted combination or note if none found):
    {combined_answer}

    ⚠️ INSTRUCTIONS:
    - The answer must be entirely in the same language as the user's message.
    - If no relevant context exists, still reply meaningfully but based solely on prior conversations.
    """

    print("\n====================== 🧠 MODEL INPUT DEBUG ======================")
    print("🧩 SYSTEM PROMPT:\n", system_prompt)
    print("\n💬 USER PROMPT:\n", user_prompt)
    print("=================================================================\n")

    try:
        response = openai.chat.completions.create(
            model=global_rag["value"],
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=global_temperature["value"],
        )

        answer = response.choices[0].message.content.strip()

        # 🪄 Debug printout of model response
        print("\n====================== 🤖 MODEL RESPONSE ======================")
        print(answer)
        print("================================================================\n")

        return answer, combined_answer

    except Exception as e:
        print(f"⚠️ Error during model completion: {str(e)}")
        traceback.print_exc()
        return f"⚠️ Error: {str(e)}", combined_answer

def generate_text_with_model(input_text, model_name=None, temperature=0.5):
    """
    Sends a plain text prompt to the configured OpenAI model and returns the output text.

    Args:
        input_text (str): The text prompt or question to send to the model.
        model_name (str): Optional. Model to use (default: global_rag["value"] if defined).
        temperature (float): Optional. Sampling temperature for creativity (0.0–1.0).

    Returns:
        str: Model-generated response text, or an error message.
    """

    # Choose default model if not passed
    try:
        model_to_use = model_name or global_rag["value"]
    except NameError:
        model_to_use = "gpt-4o-mini"  # safe fallback

    print("\n====================== 🧠 MODEL INPUT DEBUG ======================")
    print(input_text)
    print("=================================================================\n")

    try:
        response = openai.chat.completions.create(
            model=model_to_use,
            messages=[{"role": "user", "content": input_text}],
            temperature=temperature,
        )

        output_text = response.choices[0].message.content.strip()

        print("\n====================== 🤖 MODEL OUTPUT ======================")
        print(output_text)
        print("================================================================\n")

        return output_text

    except Exception as e:
        print(f"⚠️ Error during model call: {str(e)}")
        traceback.print_exc()
        return f"⚠️ Error: {str(e)}"


# --- Initial Load ---
df = load_dataset_from_google_sheet(SHEET_ID)
embeddings, texts = build_index(df)
chat_sessions = {}

# ----------------------------
# --- FastAPI + CORS + Auth
# ----------------------------
fastapi_app = FastAPI()

CONSOLE_PUBLIC_PATHS = {
    "/webhook",
    "/auth/google",
}


class ConsoleAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.method == "OPTIONS":
            return await call_next(request)

        path = request.url.path
        if path in CONSOLE_PUBLIC_PATHS:
            return await call_next(request)

        try:
            user = await load_current_user(db, request)
        except HTTPException as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.detail},
            )

        request.state.console_user = user

        requirement = resolve_route_requirement(path)
        if requirement is None:
            requirement = AUTH_ONLY

        if not user_has_requirement(
            is_superadmin=user["isSuperadmin"],
            granted=user["granted"],
            requirement=requirement,
        ):
            return JSONResponse(
                status_code=403,
                content={"detail": "You do not have access to this module"},
            )

        return await call_next(request)


# Auth first (inner), CORS last (outer) so 401/403 still get CORS headers.
fastapi_app.add_middleware(ConsoleAuthMiddleware)
fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change to specific domain in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# --- integrate socketio with fastapi
# ----------------------------
# socketio ASGI app wraps the FastAPI app at the end of the file
# use global `sio` to emit events

# ----------------------------
# --- Helpers for message storage & emit
# ----------------------------
async def emit_new_message(doc):
    """Broadcast a new message to any connected dashboard clients"""
    payload = {
        "clientNumber": doc["clientNumber"],
        "message": doc["message"],
        "direction": doc["direction"],
        "outgoingSender": doc.get("outgoingSender"),
        "timestamp": doc["timestamp"].isoformat() if isinstance(doc["timestamp"], datetime) else str(doc["timestamp"])
    }

    if "context" in doc:
        payload["context"] = doc["context"]

    # emit to channel 'new_message'
    await sio.emit("new_message", payload)
    print("🔊 Emitted new_message:", payload)


async def save_message_and_emit(client_number, direction, message, outgoing_sender=None, context=None):
    """Save message in MongoDB and notify dashboard via socketio"""
    doc = {
        "clientNumber": client_number,
        "message": message,
        "direction": direction,
        "timestamp": datetime.utcnow()
    }
    if direction == "outgoing" and outgoing_sender:
        doc["outgoingSender"] = outgoing_sender

    if context is not None:
        doc["context"] = context

    res = await messages_collection.insert_one(doc)
    doc["_id"] = str(res.inserted_id)
    await emit_new_message(doc)
    print("💾 Saved message:", doc)
    return doc

# ----------------------------
# --- Your existing webhook endpoints (modified)
# ----------------------------
# ----------------------------
# --- Console auth + access control
# ----------------------------
@fastapi_app.post("/auth/google")
async def auth_google(payload: dict = Body(...)):
    id_token_str = (payload.get("idToken") or payload.get("credential") or "").strip()
    if not id_token_str:
        raise HTTPException(status_code=400, detail="idToken is required")
    return await login_with_google(db, prop_db, id_token_str)


@fastapi_app.get("/auth/me")
async def auth_me(request: Request):
    user = getattr(request.state, "console_user", None)
    if not user:
        user = await load_current_user(db, request)
    return {
        "user": {
            "email": user["email"],
            "name": user["name"],
            "picture": user["picture"],
            "isSuperadmin": user["isSuperadmin"],
            "componentIds": user["componentIds"],
        }
    }


@fastapi_app.post("/auth/logout")
async def auth_logout():
    return {"ok": True}


@fastapi_app.get("/access/components")
async def access_components(request: Request):
    user = request.state.console_user
    if not user["isSuperadmin"]:
        raise HTTPException(status_code=403, detail="Superadmin only")
    return catalog_response()


@fastapi_app.get("/access/users")
async def access_users(
    request: Request,
    q: str = Query("", max_length=120),
    limit: int = Query(30, ge=1, le=100),
):
    user = request.state.console_user
    if not user["isSuperadmin"]:
        raise HTTPException(status_code=403, detail="Superadmin only")

    query: dict[str, Any] = {}
    term = (q or "").strip()
    if term:
        query["$or"] = [
            {"email": {"$regex": term, "$options": "i"}},
            {"displayName": {"$regex": term, "$options": "i"}},
        ]

    cursor = (
        prop_db.users.find(
            query,
            {"email": 1, "displayName": 1, "photoURL": 1, "status": 1},
        )
        .sort("displayName", 1)
        .limit(limit)
    )
    rows = await cursor.to_list(length=limit)
    emails = [normalize_email(r.get("email")) for r in rows if r.get("email")]
    super_set = set(await list_superadmins(db))

    access_map: dict[str, list[str]] = {}
    if emails:
        access_cursor = db["console_user_access"].find(
            {"email": {"$in": emails}},
            {"email": 1, "componentIds": 1},
        )
        async for doc in access_cursor:
            access_map[normalize_email(doc.get("email"))] = list(doc.get("componentIds") or [])

    users_out = []
    for row in rows:
        email = normalize_email(row.get("email"))
        if not email:
            continue
        is_sa = email in super_set
        users_out.append(
            {
                "email": email,
                "displayName": row.get("displayName") or email,
                "photoURL": row.get("photoURL") or "",
                "status": row.get("status"),
                "isSuperadmin": is_sa,
                "componentIds": [] if is_sa else access_map.get(email, []),
            }
        )
    return {"users": users_out}


@fastapi_app.put("/access/users/{email}")
async def access_users_put(email: str, request: Request, payload: dict = Body(...)):
    user = request.state.console_user
    if not user["isSuperadmin"]:
        raise HTTPException(status_code=403, detail="Superadmin only")

    target = normalize_email(email)
    prop_user = await find_prop_user(prop_db, target)
    if not prop_user:
        raise HTTPException(status_code=404, detail="User not found in Prop360 users")
    if await is_superadmin(db, target):
        raise HTTPException(
            status_code=400,
            detail="Superadmins already have access to all modules",
        )

    component_ids = payload.get("componentIds")
    if not isinstance(component_ids, list):
        raise HTTPException(status_code=400, detail="componentIds must be a list")

    saved = await set_user_component_ids(db, target, component_ids)
    return {"email": target, "componentIds": saved}


@fastapi_app.get("/access/superadmins")
async def access_superadmins_list(request: Request):
    user = request.state.console_user
    if not user["isSuperadmin"]:
        raise HTTPException(status_code=403, detail="Superadmin only")
    return {"superadmins": await list_superadmins(db)}


@fastapi_app.post("/access/superadmins")
async def access_superadmins_add(request: Request, payload: dict = Body(...)):
    user = request.state.console_user
    if not user["isSuperadmin"]:
        raise HTTPException(status_code=403, detail="Superadmin only")

    email = normalize_email(payload.get("email"))
    prop_user = await find_prop_user(prop_db, email)
    if not prop_user:
        raise HTTPException(
            status_code=404,
            detail="Email must exist in Prop360 users collection",
        )
    saved = await add_superadmin(db, email)
    return {"email": saved}


@fastapi_app.delete("/access/superadmins/{email}")
async def access_superadmins_delete(email: str, request: Request):
    user = request.state.console_user
    if not user["isSuperadmin"]:
        raise HTTPException(status_code=403, detail="Superadmin only")
    await remove_superadmin(db, email)
    return {"ok": True}


@fastapi_app.get("/webhook")
async def verify(request: Request):
    params = request.query_params
    if (
        params.get("hub.mode") == "subscribe"
        and params.get("hub.verify_token") == VERIFY_TOKEN
    ):
        return int(params.get("hub.challenge"))
    return "Verification failed", 403


@fastapi_app.post("/webhook")
async def receive(request: Request):
    global df, embeddings, texts
    global bot_active
    global model_name

    data = await request.json()
    print("📩 Incoming message:", data)

    try:
        entry = data["entry"][0]["changes"][0]["value"]
        messages = entry.get("messages")
        if not messages:
            return "EVENT_RECEIVED", 200

        msg = messages[0]
        from_number = msg["from"]

        message_id = msg["id"]

        # --- Update contact profile (name / picture) from webhook when present ---
        contacts = entry.get("contacts")
        if contacts and len(contacts) > 0:
            contact = contacts[0]
            profile = contact.get("profile") or {}
            name = profile.get("name", "").strip() or None
            # Meta may send profile picture URL in some payloads (e.g. profile.picture)
            profile_pic = profile.get("picture") or profile.get("image") or profile.get("profile_pic")
            if name or profile_pic:
                update_fields = {}
                if name:
                    update_fields["name"] = name
                if profile_pic:
                    url = profile_pic if isinstance(profile_pic, str) else (profile_pic.get("url") or profile_pic.get("link"))
                    if url:
                        update_fields["profilePicUrl"] = url
                if update_fields:
                    await configs_collection.update_one(
                        {"clientNumber": from_number},
                        {"$set": {**update_fields, "updatedAt": datetime.utcnow()}},
                        upsert=True
                    )

        # --- Prevent duplicate replies ---
        if message_id in processed_message_ids:
            print(f"⚠️ Duplicate message detected: {message_id} — skipping")
            return "EVENT_RECEIVED", 204
        processed_message_ids.add(message_id)

        # Don't lower-case message for storage — keep original for display. Keep lowercase for semantic search if desired.
        raw_text = msg.get("text", {}).get("body", "")
        text_for_search = raw_text.strip().lower()
        # Save incoming client message
        await save_message_and_emit(from_number, "incoming", raw_text)

        # Check if bot is enabled for this client
        config = await configs_collection.find_one({"clientNumber": from_number})
        if config and not config.get("botEnabled", True):
            print(f"🤖 Bot disabled for {from_number} — ignoring message.")
            return "BOT_DISABLED_FOR_CLIENT", 200

        # --- Admin commands (from admins via WhatsApp) ---
        if from_number in ADMIN_NUMBERS:
            if text_for_search.startswith("threshold="):
                try:
                    new_threshold = float(text_for_search.split("=", 1)[1])
                    global_threshold["value"] = new_threshold
                    await send_whatsapp_message(from_number, f"✅ Threshold updated to {new_threshold}")
                    print(f"⚙️ Threshold updated to {new_threshold} by admin.")
                except ValueError:
                    await send_whatsapp_message(from_number, "⚠️ Invalid threshold format. Use like: threshold=0.35")
                return "THRESHOLD_UPDATED", 200

            # Top_k update
            if text_for_search.startswith("top_k="):
                try:
                    new_top_k = int(text_for_search.split("=", 1)[1])
                    global_top_k["value"] = new_top_k
                    await send_whatsapp_message(from_number, f"✅ top_k updated to {new_top_k}")
                    print(f"⚙️ top_k updated to {new_top_k} by admin.")
                except ValueError:
                    await send_whatsapp_message(from_number, "⚠️ Invalid top_k format. Use like: top_k=2")
                return "TOPK_UPDATED", 200

            if text_for_search.startswith("temperature="):
                try:
                    new_temperature = float(text_for_search.split("=", 1)[1])
                    global_temperature["value"] = new_temperature
                    await send_whatsapp_message(from_number, f"✅ temperature updated to {new_temperature}")
                    print(f"⚙️ temperature updated to {new_temperature} by admin.")
                except ValueError:
                    await send_whatsapp_message(from_number, "⚠️ Invalid temperature format. Use like: temperature=0.1")
                return "TEMPERATURE_UPDATED", 200

            if text_for_search == "status":
                status_message = (
                    f"📊 *Current Bot Configuration:*\n"
                    f"• Threshold: {global_threshold['value']}\n"
                    f"• Top K: {global_top_k['value']}\n"
                    f"• Temperature: {global_temperature['value']}\n"
                    f"• Bot Active: {'✅ Yes' if bot_active else '⏸ No'}"
                )
                await send_whatsapp_message(from_number, status_message)
                print(f"ℹ️ Status requested by admin: {status_message}")
                return "STATUS_SENT", 200

            if text_for_search.startswith("rag="):
                try:
                    new_rag_model = text_for_search.split("=", 1)[1].strip()
                    global_rag["value"] = new_rag_model  # store as string
                    await send_whatsapp_message(from_number, f"✅ Rag model updated to {new_rag_model}")
                    print(f"⚙️ Rag model updated to {new_rag_model} by admin.")
                except Exception as e:
                    await send_whatsapp_message(from_number, f"⚠️ Failed to update RAG model: {e}")
                return "THRESHOLD_UPDATED", 200

            if text_for_search == "prompt":
                prompt_message = f"📊 *Current RAG Prompt:*\n{system_prompt_text}"
                await send_whatsapp_message(from_number, prompt_message)
                print(f"ℹ️ prompt requested by admin: {prompt_message}")
                return "PROMPT_SENT", 200

            if text_for_search == "stop":
                bot_active = False
                await send_whatsapp_message(from_number, "⏸ Bot paused globally.")
                print("🚫 Bot paused by admin.")
                return "BOT_PAUSED", 200

            if text_for_search == "start":
                bot_active = True
                await send_whatsapp_message(from_number, "▶️ Bot resumed globally.")
                print("✅ Bot resumed by admin.")
                return "BOT_RESUMED", 200

            if text_for_search.startswith("refresh"):
                print("🔄 Admin requested dataset refresh...")
                df = load_dataset_from_google_sheet(SHEET_ID)

                if "2" in text_for_search:
                    model_name = "text-embedding-3-large"
                else:
                    model_name = "text-embedding-3-small"

                embeddings, texts = build_index(df, model_name=model_name)
                await send_whatsapp_message(from_number, "🔁 Dataset refreshed successfully.")
                print("✅ Dataset refreshed.")
                return "REFRESH_OK", 200

        # --- If bot is paused globally ---
        if not bot_active:
            print("🤖 Bot is paused — ignoring messages.")
            return "BOT_INACTIVE", 200

        # --- Regular user flow ---
        delay = random.uniform(5, 10)
        print(f"⏳ Simulating human typing... waiting {delay:.2f} seconds")
        await asyncio.sleep(delay)

        chat_history = chat_sessions.get(from_number, [])
        combined_answer, results = semantic_search(
            text_for_search, df, embeddings, texts,
            model_name=model_name,
            top_k=global_top_k["value"],
            threshold=global_threshold["value"]
        )

        rag_response, context_used = generate_rag_response(
            text_for_search, combined_answer, chat_history
        )

        detected_language = generate_text_with_model(f"""
        What language is this text in (only return the language name): {raw_text}
        """)

        print("Detected Language:", detected_language)

        translated_text = generate_text_with_model(f"""
        You are a translation assistant.
        If the following text is already written in {detected_language}, return it exactly as is.
        Otherwise, translate it into {detected_language}.
        Return only the translated text — no explanations, no prefixes.

        Text:
        {rag_response}
        """)

        chat_history.append((raw_text, translated_text, context_used))
        chat_sessions[from_number] = chat_history

        # --- Send reply to WhatsApp ---
        url = f"https://graph.facebook.com/v21.0/{PHONE_NUMBER_ID}/messages"
        headers = {
            "Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}",
            "Content-Type": "application/json",
        }
        payload = {
            "messaging_product": "whatsapp",
            "to": from_number,
            "text": {"body": translated_text},
        }
        print("📩 Sending to WhatsApp:", payload)
        # Use httpx async to send
        async with httpx.AsyncClient() as client:
            resp = await client.post(url, headers=headers, json=payload)
            print("📤 WhatsApp response:", resp.status_code, resp.text)

        # Save outgoing bot message and emit to dashboards
        await save_message_and_emit(from_number, "outgoing", translated_text, outgoing_sender="bot", context=context_used)

    except Exception as e:
        print("⚠️ Error handling message:", e)
        traceback.print_exc()

    return "EVENT_RECEIVED", 200

# create indexes (safe to call repeatedly)
@fastapi_app.on_event("startup")
async def ensure_indexes():
    await messages_collection.create_index([("clientNumber", 1), ("timestamp", 1)])
    await prop_db.groups.create_index("nameKey", unique=True)
    await seed_superadmins(db)
    if not scheduled_jobs_enabled():
        print("SCHEDULED_JOBS_ENABLED=false — all scheduled jobs skipped")
        return

    start_tax_emails_scheduler(prop_db)
    start_scheduler(prop_db)
    start_followup_email_scheduler(prop_db)
    start_daily_activity_emails_scheduler(prop_db, db)
    start_incomplete_timetables_email_scheduler(prop_db, db)
    start_incomplete_cashflows_email_scheduler(prop_db, db)
    start_operator_activity_email_scheduler(prop_db, db)
    start_sync_cashflow_refs_scheduler(prop_db, db)
    start_sync_timetable_refs_scheduler(prop_db, db)
    start_recurrent_accrual_scheduler(prop_db, db)
    # Do not block API readiness on a long ownership transfer run.
    asyncio.create_task(transfer_ownership(prop_db))
    start_activity_summary_emails_scheduler(db)
    start_lease_expiry_scheduler(db, prop_db)
    start_passport_expiry_scheduler(db, prop_db)
    start_ide_expiry_scheduler(db, prop_db)
    start_property_match_scheduler(db, prop_db)
    start_common_expenses_owner_email_scheduler(db, prop_db)

# --- Admin HTTP endpoint to send message from dashboard ---
@fastapi_app.post("/send")
async def send_from_dashboard(request: Request):
    """
    Body: {"client_number": "923...", "message": "text", "admin_number": "306..."}
    admin_number optional, but validate admin in production.
    """
    body = await request.json()
    client_number = body.get("client_number")
    message = body.get("message")
    admin_number = body.get("admin_number")

    if not client_number or not message:
        return {"error": "client_number and message required"}, 400

    # Optional: validate admin_number in production
    if admin_number and admin_number not in ADMIN_NUMBERS:
        return {"error": "unauthorized admin"}, 403

    # send via existing helper
    await send_whatsapp_message(client_number, message)

    # store as outgoing/admin (no sentBy field in your final schema)
    await save_message_and_emit(client_number, "outgoing", message, outgoing_sender="admin")
    return {"status": "sent"}


# --- Endpoint to list unique conversations (latest message per client) ---
@fastapi_app.get("/conversations")
async def get_conversations(
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100)
):
    """
    Returns paginated list of conversations (latest message per client)
    """

    skip = (page - 1) * limit

    # ---------- Aggregation Pipeline ----------
    pipeline = [
        {"$sort": {"timestamp": -1}},

        {
            "$group": {
                "_id": "$clientNumber",
                "lastMessage": {"$first": "$message"},
                "direction": {"$first": "$direction"},
                "outgoingSender": {"$first": "$outgoingSender"},
                "lastTimestamp": {"$first": "$timestamp"}
            }
        },

        {"$sort": {"lastTimestamp": -1}},

        {
            "$lookup": {
                "from": "configs",            # collection name
                "localField": "_id",           # clientNumber from messages
                "foreignField": "clientNumber",
                "as": "client"
            }
        },

        {
            "$addFields": {
                "clientName": {
                    "$ifNull": [
                        {"$arrayElemAt": ["$client.name", 0]},
                        ""
                    ]
                },
                "profilePicUrl": {"$arrayElemAt": ["$client.profilePicUrl", 0]}
            }
        },

        {"$skip": skip},
        {"$limit": limit}
    ]

    cursor = messages_collection.aggregate(pipeline)

    conversations = []

    async for doc in cursor:
        conversations.append({
            "clientNumber": doc["_id"],
            "clientName": doc.get("clientName", ""),
            "lastMessage": doc.get("lastMessage"),
            "direction": doc.get("direction"),
            "outgoingSender": doc.get("outgoingSender"),
            "lastTimestamp": (
                doc["lastTimestamp"].isoformat()
                if doc.get("lastTimestamp")
                else None
            ),
            "profilePicUrl": doc.get("profilePicUrl"),
        })

    count_pipeline = [
        {"$group": {"_id": "$clientNumber"}},
        {"$count": "total"}
    ]

    count_cursor = messages_collection.aggregate(count_pipeline)
    count_doc = await count_cursor.to_list(length=1)
    total = count_doc[0]["total"] if count_doc else 0

    return {
        "page": page,
        "limit": limit,
        "total": total,
        "items": conversations
    }



# --- Get chat history for a client ---
@fastapi_app.get("/chats/{client_number}")
async def get_chat(client_number: str):
    cursor = messages_collection.find({"clientNumber": client_number}).sort("timestamp", 1)
    out = []
    async for doc in cursor:
        out.append({
            "clientNumber": doc["clientNumber"],
            "message": doc["message"],
            "direction": doc["direction"],
            "outgoingSender": doc.get("outgoingSender"),
            "timestamp": doc["timestamp"].isoformat() if isinstance(doc["timestamp"], datetime) else str(doc["timestamp"]),
            "context": doc.get("context")
        })
    return {"messages": out}


@fastapi_app.post("/client-bot-toggle")
async def toggle_bot(request: Request):
    data = await request.json()
    client_number = data.get("clientNumber")
    bot_enabled = data.get("botEnabled", True)

    if not client_number:
        return {"error": "clientNumber is required"}

    await configs_collection.update_one(
        {"clientNumber": client_number},
        {"$set": {"botEnabled": bot_enabled}},
        upsert=True
    )
    return {"status": "ok", "botEnabled": bot_enabled}

@fastapi_app.get("/get-client-config")
async def get_client_config(clientNumber: str):
    if not clientNumber:
        return JSONResponse(status_code=400, content={"error": "clientNumber is required"})

    config = await configs_collection.find_one({"clientNumber": clientNumber})
    if not config:
        return {"clientNumber": clientNumber, "botEnabled": True}  # default True

    return {"clientNumber": clientNumber, "botEnabled": config.get("botEnabled", True)}

# --- 🟢 GET /profile-photo endpoint ---
@fastapi_app.get("/profile-photo/{client_number:path}")
async def get_profile_photo(client_number: str):
    """Return profile picture URL for a contact if we have it (e.g. from webhook)."""
    doc = await configs_collection.find_one({"clientNumber": client_number})
    url = doc.get("profilePicUrl") if doc else None
    return {"url": url}

def _build_prop360_contact_payload(name: str, phone: str, info: str) -> dict:
    return {
        "data": {
            "Full Name": name,
            "Phone Number": phone,
            "Contact Description": info or "",
        }
    }


def _extract_prop360_contact_id(result: dict) -> str | None:
    contact_id = result.get("contact", {}).get("id") or result.get("data", {}).get("id")
    if contact_id:
        return str(contact_id)
    return None


async def create_contact_in_prop360_with_data(data: dict) -> str:
    if not PROP_AUTH_TOKEN:
        raise HTTPException(status_code=500, detail="PROP_AUTH_TOKEN is not configured")

    payload = {"data": data}
    headers = {
        "Authorization": f"Bearer {PROP_AUTH_TOKEN}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient() as client:
        resp = await client.post(
            f"{PROP360_INTEGRATION_BASE_URL}/contacts",
            json=payload,
            headers=headers,
            timeout=30,
        )

    if resp.status_code not in (200, 201):
        raise HTTPException(
            status_code=502,
            detail=f"Failed to create contact in Prop360: {resp.status_code} {resp.text}",
        )

    contact_id = _extract_prop360_contact_id(resp.json())
    if not contact_id:
        raise HTTPException(
            status_code=502,
            detail="Prop360 contact creation succeeded but no contact id was returned",
        )

    return contact_id


async def create_contact_in_prop360(name: str, phone: str, info: str) -> str:
    payload = _build_prop360_contact_payload(name, phone, info)
    return await create_contact_in_prop360_with_data(payload["data"])


# --- 🟢 GET /details endpoint ---
@fastapi_app.get("/details")
async def get_details(client: str):
    """Fetch name, info and profile picture for a given client number"""
    doc = await configs_collection.find_one({"clientNumber": client})
    if not doc:
        # If not found, return empty fields for frontend to fill
        return {"name": "", "info": "", "profilePicUrl": None}
    return {
        "name": doc.get("name", ""),
        "info": doc.get("info", ""),
        "profilePicUrl": doc.get("profilePicUrl"),
    }

# --- 🟢 PUT /details endpoint ---
@fastapi_app.put("/details")
async def update_details(request: Request):
    """Update or create client details; create Prop360 contact only on first save"""
    body = await request.json()
    client_number = body.get("client")
    name = (body.get("name") or "").strip()
    info = body.get("info", "") or ""

    if not client_number:
        raise HTTPException(status_code=400, detail="Client number is required")
    if not name:
        raise HTTPException(status_code=400, detail="Name is required")

    existing = await configs_collection.find_one({"clientNumber": client_number})
    contact_id = existing.get("contactId") if existing else None

    if not contact_id:
        contact_id = await create_contact_in_prop360(name, client_number, info)

    update_fields = {
        "name": name,
        "info": info,
        "updatedAt": datetime.utcnow(),
    }
    if not existing or not existing.get("contactId"):
        update_fields["contactId"] = contact_id

    await configs_collection.update_one(
        {"clientNumber": client_number},
        {"$set": update_fields},
        upsert=True,
    )

    print(
        f"✅ Updated details for {client_number}: "
        f"name={name}, info={info}, contactId={contact_id}"
    )
    return {
        "status": "success",
        "message": "Details updated",
        "contactId": contact_id,
    }


@fastapi_app.api_route("/", methods=["GET", "POST", "HEAD"])
async def root():
    return {"message": "Hello World"}

@fastapi_app.post("/send-bulk-email")
async def send_bulk_email_drive(drive_link: str = Form(...), sheet_name: str = Form("Sheet1")):
    """
    Send bulk emails from a public Google Sheet.
    - Required columns: subject | content | recipients
    - Optional: attachments | cc | bcc
    - attachments: comma-separated public Drive links
      * Empty attachments are skipped
      * Failed downloads of non-empty attachments count as a failure
    """
    try:
        # Convert Google Sheets link to CSV
        if "docs.google.com/spreadsheets" in drive_link:
            try:
                file_id = drive_link.split("/d/")[1].split("/")[0]
                safe_sheet_name = quote(sheet_name)
                drive_link = f"https://docs.google.com/spreadsheets/d/{file_id}/gviz/tq?tqx=out:csv&sheet={safe_sheet_name}"
                print(f"✅ Converted Google Sheet link: {drive_link}")
            except IndexError:
                raise HTTPException(status_code=400, detail="Invalid Google Sheets link")

        # Download CSV
        df = pd.read_csv(drive_link)
        print(f"✅ Loaded {len(df)} rows from Google Sheet")

        # Validate required columns
        required_columns = {"subject", "content", "recipients"}
        missing = required_columns - set(df.columns)
        if missing:
            raise HTTPException(status_code=400, detail=f"Missing required columns: {missing}")

        EMAIL_ADDRESS = os.getenv("EMAIL_ADDRESS")
        EMAIL_PASSWORD = os.getenv("EMAIL_APP_PASSWORD")
        if not EMAIL_ADDRESS or not EMAIL_PASSWORD:
            raise HTTPException(status_code=400, detail="Missing EMAIL_ADDRESS or EMAIL_APP_PASSWORD env vars")

        sent_count = 0
        failed = []

        async with httpx.AsyncClient() as client:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
                smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)

                for _, row in df.iterrows():
                    try:
                        msg = EmailMessage()
                        msg["Subject"] = str(row["subject"])
                        msg["From"] = EMAIL_ADDRESS

                        # Recipients
                        recipients = [r.strip() for r in str(row["recipients"]).split(",") if r.strip()]
                        msg["To"] = ", ".join(recipients)

                        # Optional CC/BCC
                        cc_list = [r.strip() for r in str(row.get("cc", "")).split(",") if r.strip()]
                        bcc_list = [r.strip() for r in str(row.get("bcc", "")).split(",") if r.strip()]
                        if cc_list:
                            msg["Cc"] = ", ".join(cc_list)

                        # Content
                        content = str(row["content"])
                        if "<" in content and ">" in content:
                            msg.add_alternative(content, subtype="html")
                        else:
                            msg.set_content(content)

                        # Attachments (Drive links)
                        # Attachments (Drive links)
                        attachments_col = row.get("attachments")
                        if pd.notna(attachments_col) and str(attachments_col).strip() != "":
                            for att_link in str(attachments_col).split(","):
                                att_link = att_link.strip()
                                if not att_link:
                                    continue
                                try:
                                    # --- Convert Google Drive share link to direct download link ---
                                    if "drive.google.com" in att_link:
                                        if "/file/d/" in att_link:
                                            file_id = att_link.split("/d/")[1].split("/")[0]
                                            att_link = f"https://drive.google.com/uc?export=download&id={file_id}"
                                        elif "id=" in att_link:
                                            file_id = att_link.split("id=")[1].split("&")[0]
                                            att_link = f"https://drive.google.com/uc?export=download&id={file_id}"
                                        # else leave as-is; may be invalid, will error out

                                    att_resp = await client.get(att_link, headers={"User-Agent": "Mozilla/5.0"},
                                                                follow_redirects=True)
                                    if att_resp.status_code != 200:
                                        raise Exception(f"Attachment download failed (status {att_resp.status_code})")

                                    # Extract filename from Content-Disposition
                                    cd = att_resp.headers.get("Content-Disposition")
                                    if cd and "filename=" in cd:
                                        filename = cd.split("filename=")[1].strip(' "')
                                    else:
                                        # fallback if header not present
                                        filename = att_link.split("/")[-1]

                                    ctype, encoding = mimetypes.guess_type(filename)
                                    if ctype is None or encoding is not None:
                                        ctype = "application/octet-stream"
                                    maintype, subtype = ctype.split("/", 1)

                                    msg.add_attachment(att_resp.content, maintype=maintype, subtype=subtype,
                                                       filename=filename)

                                except Exception as e:
                                    # Non-empty attachment failed → count as failure
                                    raise Exception(f"Attachment error for {att_link}: {e}")

                        smtp.send_message(msg, to_addrs=recipients + cc_list + bcc_list)
                        sent_count += 1
                        print(f"✅ Sent email to {recipients}")

                    except Exception as e:
                        print(f"❌ Failed to send email to {row.get('recipients')}: {e}")
                        failed.append({"recipients": row.get("recipients"), "error": str(e)})

        return {"status": "done", "sent": sent_count, "failed": failed}

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

def get_file_type(file_bytes: bytes, filename: str = None):
    """
    Determine file type: 'jpeg', 'png', 'pdf', etc.
    - If PIL can open it → image
    - If filename ends with .pdf or content starts with PDF signature → pdf
    """
    # Try image first
    try:
        img = Image.open(io.BytesIO(file_bytes))
        return img.format.lower()  # 'jpeg', 'png', etc.
    except Exception:
        pass

    # Check for PDF signature
    if file_bytes[:4] == b"%PDF" or (filename and filename.lower().endswith(".pdf")):
        return "pdf"

    return None

def extract_csv_from_image(file_bytes: bytes, fields_to_extract: list[str]):
    file_type = get_file_type(file_bytes)
    if not file_type:
        raise ValueError("Cannot determine image type")
    if file_type not in ("jpeg", "jpg", "png", "pdf"):
        raise ValueError(f"Unsupported file type: {file_type}")

    fields_list = ", ".join(fields_to_extract)

    prompt = f"""
    You are a data extraction engine. Follow instructions exactly.

    Extract the following fields from the document: {fields_list}.

    - Output must be CSV only, no markdown or extra text.
    - First line must contain these exact headers in the same order: {fields_list}.
    - Every row must match this column structure.
    - If a field is missing, leave it blank.
    - Dates must be normalized to YYYY-MM-DD format.
    - In numbers, decimal must be shown with . instead of ,
    - Preserve the content of each field exactly as it appears in the document.
    """

    return generate_text_from_document(prompt, file_bytes)

def submit_to_prop360(row: dict, auth_token: str, mapping: dict):
    """
    row: extracted CSV row with standardized headers (transaction_date, amount, etc.)
    mapping: {prop_field_id: 'header1,header2,...'}
    """

    prop_to_headers = defaultdict(list)
    for csv_header, prop_field_id in mapping.items():
        prop_to_headers[prop_field_id].append(csv_header)

    # Step 2: Merge values for each prop_field_id
    data_payload = {}
    for prop_field_id, headers in prop_to_headers.items():
        merged_value = " _ ".join([row.get(h, "") for h in headers])
        data_payload[prop_field_id] = merged_value

    data_payload["attachedForms"] = []
    data_payload["field-1757605870503-s1lu31him"] = "Abu-Bakr"

    payload = {
        "formId": "68c2eb885d8b5ec633d3be86",
        "indicator": "custom-a462rgbzo",
        "owner": "XkPoOtdoSxSe5CbRfK4zZBmaZnR2",
        "isPublic": False,
        "destructive": False,
        "data": data_payload
    }

    r = httpx.post(
        PROP360_URL,
        json=payload,
        headers={"Authorization": f"Bearer {auth_token}"}
    )

    return r.status_code, r.text

def extract_folder_id(url: str):
    match = re.search(r"/folders/([a-zA-Z0-9_-]+)", url)
    if not match:
        raise ValueError("Invalid public folder link")
    return match.group(1)

async def list_files_in_folder(folder_id: str):
    url = (
        "https://www.googleapis.com/drive/v3/files"
        f"?q='{folder_id}'+in+parents"
        "&fields=files(id,name,mimeType)"
        f"&key={GOOGLE_API_KEY}"
    )
    async with httpx.AsyncClient() as client:
        res = await client.get(url)
        return res.json().get("files", [])

@fastapi_app.get("/bank-imports/accounts")
async def bank_imports_list_accounts():
    await ensure_default_accounts(db)
    return {"accounts": await list_accounts(db)}


@fastapi_app.post("/bank-imports/accounts")
async def bank_imports_create_account(payload: dict = Body(...)):
    await ensure_default_accounts(db)
    try:
        account = await upsert_account(db, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"account": account}


@fastapi_app.patch("/bank-imports/accounts/{account_id}")
async def bank_imports_update_account(account_id: str, payload: dict = Body(...)):
    try:
        account = await upsert_account(db, payload, account_id=account_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"account": account}


@fastapi_app.get("/bank-imports/payees")
async def bank_imports_list_payees():
    await ensure_default_payees(db)
    return {"payees": await list_payees(db)}


@fastapi_app.post("/bank-imports/payees")
async def bank_imports_create_payee(payload: dict = Body(...)):
    await ensure_default_payees(db)
    try:
        payee = await upsert_payee(db, payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"payee": payee}


@fastapi_app.patch("/bank-imports/payees/{payee_id}")
async def bank_imports_update_payee(payee_id: str, payload: dict = Body(...)):
    try:
        payee = await upsert_payee(db, payload, payee_id=payee_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"payee": payee}


@fastapi_app.delete("/bank-imports/payees/{payee_id}")
async def bank_imports_delete_payee(payee_id: str):
    try:
        await delete_payee(db, payee_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@fastapi_app.get("/bank-imports/trx-descriptions")
async def bank_imports_trx_descriptions():
    return {"trxDescriptions": TRX_DESCRIPTIONS}


@fastapi_app.get("/bank-imports")
async def bank_imports_list(limit: int = Query(30, ge=1, le=100)):
    return {"imports": await list_imports(db, limit=limit)}


@fastapi_app.post("/bank-imports/upload")
async def bank_imports_upload(
    accountId: str = Form(...),
    file: UploadFile = File(...),
    savedBy: str = Form(""),
):
    await ensure_default_accounts(db)
    accounts = await list_accounts(db)
    account = next((a for a in accounts if a["id"] == accountId), None)
    if not account:
        raise HTTPException(status_code=404, detail="Account not found.")
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    filename = file.filename or "statement.xlsx"
    try:
        session = await create_import_session(
            db,
            prop_db,
            account=account,
            filename=filename,
            file_bytes=file_bytes,
            saved_by=(savedBy or "").strip(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"import": session}


@fastapi_app.get("/bank-imports/{import_id}")
async def bank_imports_get(import_id: str):
    try:
        session = await get_import(db, import_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid import id.")
    if not session:
        raise HTTPException(status_code=404, detail="Import not found.")
    return {"import": session}


@fastapi_app.delete("/bank-imports/{import_id}")
async def bank_imports_delete(import_id: str):
    try:
        deleted = await delete_import(db, import_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid import id.")
    if not deleted:
        raise HTTPException(status_code=404, detail="Import not found.")
    return {"ok": True}


@fastapi_app.patch("/bank-imports/{import_id}")
async def bank_imports_patch(import_id: str, payload: dict = Body(...)):
    try:
        session = await patch_import_rows(
            db,
            prop_db,
            import_id,
            rows_patch=payload.get("rows"),
            confirm_all_suggested=bool(payload.get("confirmAllSuggested")),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"import": session}


@fastapi_app.post("/bank-imports/{import_id}/save")
async def bank_imports_save(import_id: str, payload: dict = Body(default=None)):
    body = payload or {}
    try:
        session = await save_import(
            db,
            prop_db,
            import_id,
            saved_by=(body.get("savedBy") or "").strip(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"import": session, "saveResult": session.get("saveResult")}


@fastapi_app.post("/bank-imports/contacts")
async def bank_imports_create_contact(payload: dict = Body(...)):
    name = (payload.get("name") or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="name is required.")
    try:
        contact = await create_simple_contact(prop_db, name=name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {"contact": contact}


@fastapi_app.post("/bank-statements/from-drive-folder")
async def process_from_drive_folder(folder_link: str = Body(...), auth_token: str = Body(...), mapping: dict = Body(None)):
    if not mapping:
        return {"processed": [], "message": "No mapping provided, nothing to process."}

    folder_id = extract_folder_id(folder_link)

    files = await list_files_in_folder(folder_id)

    if not files:
        return {"processed": []}

    fields_to_extract = list(mapping.keys()) if mapping else []
    all_results = []

    async with httpx.AsyncClient() as client:
        for f in files:
            allowed_mimes = [
                "image/jpeg",
                "image/png",
                "image/jpg",
                "application/pdf",
            ]

            if f["mimeType"] not in allowed_mimes:
                continue

            download_url = f"https://drive.google.com/uc?export=download&id={f['id']}"
            response = await client.get(download_url, follow_redirects=True)
            image_bytes = response.content

            csv_text = extract_csv_from_image(image_bytes, fields_to_extract)

            rows = csv.DictReader(csv_text.splitlines())

            for row in rows:
                status, response = submit_to_prop360(row, auth_token, mapping)
                all_results.append({
                    "file": f["name"],
                    "row": row,
                    "status": status,
                    "response": response
                })

    return {"processed": all_results}


@fastapi_app.post("/cashflows/extract-from-document")
async def extract_cashflow_from_document(
    file: UploadFile = File(...),
    document_type: str = Query(..., description="Document type, e.g. electricity_bill"),
):
    """
    Extract Prop360 cashflow `data` fields from a bill document (PDF/image).
    Currently supports: electricity_bill, common_expenses, water_bill, bank_receipt, invoice, e_paravolo

    For invoices, also ensures the issuer contact exists (create if missing).
    Contact match/create failures never block the cashflow extraction response.
    """
    try:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        normalized = normalize_document_type(document_type)
        contact_result = None

        if normalized == DOCUMENT_TYPE_INVOICE:
            # Single OpenAI vision pass: cashflow fields + issuer contact ensure
            invoice_extracted = _extract_invoice(
                file_bytes, filename=file.filename
            )
            data = build_invoice_cashflow_data(invoice_extracted)
            contact_result = await _ensure_invoice_issuer_contact_best_effort(
                invoice_extracted
            )
        else:
            data = extract_cashflow_data_from_document(
                file_bytes,
                document_type=document_type,
                filename=file.filename,
            )

        response: dict[str, Any] = {"data": data}
        if contact_result is not None:
            response["contact"] = contact_result
        return response
    except ValueError as exc:
        detail = str(exc)
        if "not supported" in detail.lower():
            raise HTTPException(status_code=422, detail=detail) from exc
        raise HTTPException(status_code=400, detail=detail) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@fastapi_app.post("/expense-sheet-accruals/extract")
async def expense_sheet_accruals_extract(file: UploadFile = File(...)):
    """Extract expense-sheet line items into an approve/reject preview (no writes)."""
    try:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        preview = await extract_expense_sheet_preview(
            prop_db, file_bytes, filename=file.filename
        )
        return preview
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@fastapi_app.post("/expense-sheet-accruals/create")
async def expense_sheet_accruals_create(
    file: UploadFile = File(...),
    lines: str = Form(...),
):
    """Create Accrual/Other cashflows for approved rows; attaches original sheet PDF/image."""
    try:
        parsed_lines = json.loads(lines)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="lines must be valid JSON.") from exc
    if not isinstance(parsed_lines, list) or not parsed_lines:
        raise HTTPException(status_code=400, detail="lines must be a non-empty array.")
    approved = [
        line
        for line in parsed_lines
        if isinstance(line, dict) and line.get("approved") is not False
    ]
    if not approved:
        raise HTTPException(status_code=400, detail="No approved lines to create.")
    try:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        result = await create_approved_expense_sheet_cashflows(
            approved,
            file_bytes=file_bytes,
            filename=file.filename,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


async def _ensure_invoice_issuer_contact_best_effort(
    invoice_extracted: dict,
) -> dict | None:
    """
    Match or create the invoice issuer contact. Never raises — returns None on skip/failure.
    """
    try:
        issuer_fields = issuer_fields_from_invoice_extraction(invoice_extracted)
        issuer = issuer_fields.get("issuer") or ""
        tax_id = issuer_fields.get("taxId") or ""
        if not tax_id and not issuer:
            return None

        existing, matched_by = await find_existing_contact(
            prop_db,
            tax_id=tax_id,
            email=issuer_fields.get("email") or "",
            phone=issuer_fields.get("phone") or "",
        )
        if existing:
            return serialize_contact_result(
                status="existing",
                contact_id=str(existing.get("_id")),
                matched_by=matched_by,
                extracted=issuer_fields,
                contact=contact_summary_from_doc(existing),
            )

        payload = build_contact_payload_from_invoice(issuer_fields)
        contact_id = await create_contact_in_prop360_with_data(payload["data"])
        return serialize_contact_result(
            status="created",
            contact_id=contact_id,
            matched_by=None,
            extracted=issuer_fields,
        )
    except Exception:
        traceback.print_exc()
        return None


@fastapi_app.post("/contacts/from-invoice")
async def create_contact_from_invoice(file: UploadFile = File(...)):
    """
    Extract invoice issuer details, match an existing contact by AFM/Tax Number,
    then email, then phone, and create a Prop360 contact only when none exists.
    """
    try:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        extracted = extract_issuer_from_invoice(file_bytes, filename=file.filename)
        issuer = extracted.get("issuer") or ""
        tax_id = extracted.get("taxId") or ""

        if not tax_id and not issuer:
            raise HTTPException(
                status_code=400,
                detail="Could not identify invoice issuer (no tax ID or company name found)",
            )

        existing, matched_by = await find_existing_contact(
            prop_db,
            tax_id=tax_id,
            email=extracted.get("email") or "",
            phone=extracted.get("phone") or "",
        )
        if existing:
            contact_id = str(existing.get("_id"))
            return serialize_contact_result(
                status="existing",
                contact_id=contact_id,
                matched_by=matched_by,
                extracted=extracted,
                contact=contact_summary_from_doc(existing),
            )

        payload = build_contact_payload_from_invoice(extracted)
        contact_id = await create_contact_in_prop360_with_data(payload["data"])
        return serialize_contact_result(
            status="created",
            contact_id=contact_id,
            matched_by=None,
            extracted=extracted,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        detail = str(exc)
        if "not supported" in detail.lower():
            raise HTTPException(status_code=422, detail=detail) from exc
        raise HTTPException(status_code=400, detail=detail) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@fastapi_app.get("/utilities/incomplete-timetables")
async def incomplete_timetables_list(
    period: str = Query("yesterday"),
    page: int = Query(1, ge=1),
    page_size: int = Query(INCOMPLETE_TT_PAGE_SIZE, ge=1, le=100),
    q: str | None = Query(None),
):
    """
    Agents with incomplete timetable counts (missing contact and/or property).
    period: yesterday | last-2-days | YYYY-MM (2026) | all
    """
    try:
        return await list_incomplete_timetables(
            prop_db,
            period=period,
            page=page,
            page_size=page_size,
            q=q,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@fastapi_app.get("/utilities/incomplete-timetables/{user_id}")
async def incomplete_timetables_detail(
    user_id: str,
    period: str = Query("yesterday"),
):
    """Incomplete timetable activity links for one agent (metadata.createdBy)."""
    try:
        return await get_incomplete_timetables_for_user(
            prop_db,
            user_id,
            period=period,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@fastapi_app.get("/utilities/incomplete-cashflows")
async def incomplete_cashflows_list(
    period: str = Query("yesterday"),
    page: int = Query(1, ge=1),
    page_size: int = Query(INCOMPLETE_CF_PAGE_SIZE, ge=1, le=100),
    q: str | None = Query(None),
):
    """
    Agents with incomplete cashflow counts (missing contact/owner and/or property).
    period: yesterday | last-2-days | YYYY-MM (2026) | all
    Filtered by metadata.createdAt.
    """
    try:
        return await list_incomplete_cashflows(
            prop_db,
            period=period,
            page=page,
            page_size=page_size,
            q=q,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@fastapi_app.get("/utilities/incomplete-cashflows/{user_id}")
async def incomplete_cashflows_detail(
    user_id: str,
    period: str = Query("yesterday"),
):
    """Incomplete cashflow links for one agent (metadata.createdBy)."""
    try:
        return await get_incomplete_cashflows_for_user(
            prop_db,
            user_id,
            period=period,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@fastapi_app.get("/utilities/operator-activity")
async def operator_activity_list(
    view: str = Query("day"),
    date: str | None = Query(None),
):
    """
    Rank active users by session active minutes for a Greece-local period.
    view: day | week | month
    date: YYYY-MM-DD anchor (defaults to today in Europe/Athens)
    """
    try:
        return await get_operator_activity_report(
            prop_db,
            view=view,
            date_str=date,
            end_at_now=False,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@fastapi_app.get("/utilities/operator-activity/{firebase_id}")
async def operator_activity_detail(
    firebase_id: str,
    view: str = Query("day"),
    date: str | None = Query(None),
):
    """Session activity timeline for one operator (Greece-local timestamps)."""
    try:
        return await get_operator_activity_detail(
            prop_db,
            firebase_id,
            view=view,
            date_str=date,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@fastapi_app.get("/utilities/duplicates")
async def get_duplicate_fields():
    """
    Returns duplicate values for name, phone, email along with their formIds.
    Matches the MongoDB aggregation you shared.
    """
    pipeline = [
        {
            "$match": {
                "indicator": "contacts",
                "merchantId": "34137234-52fe-430c-a97d-df3e16525e71"
            }
        },
        {
            "$project": {
                "_id": "$_id",
                "name": "$data.field-1741774547654-ngd30kdcz",
                "phone": "$data.field-1741778098761-w10f6zg6y",
                "email": "$data.field-1741774690043-v7jylsjj2"
            }
        },
        {
            "$project": {
                "fields": [
                    {"k": "name", "v": "$name", "_id": "$_id"},
                    {"k": "phone", "v": "$phone", "_id": "$_id"},
                    {"k": "email", "v": "$email", "_id": "$_id"}
                ]
            }
        },
        {"$unwind": "$fields"},
        {
            "$group": {
                "_id": {"field": "$fields.k", "value": "$fields.v"},
                "ids": {"$addToSet": "$fields._id"},
                "count": {"$sum": 1}
            }
        },
        {
            "$match": {
                "count": {"$gt": 1},
                "_id.value": {"$ne": None}
            }
        }
    ]

    cursor = prop_db.formdatas.aggregate(pipeline)
    results = []
    async for doc in cursor:
        results.append({
            "field": doc["_id"]["field"],
            "value": doc["_id"]["value"],
            "ids": [str(_id) for _id in doc["ids"]],
            "count": doc["count"]
        })

    return {"duplicates": results}

@fastapi_app.get("/utilities/duplicates-v2")
async def get_duplicate_fields_v2():
    """
    Returns duplicate values for name, phone, email
    along with full contact info:
    - contactUrl
    - createdAt
    - ownerName
    - ownerEmail
    """

    pipeline = [
        # 1️⃣ Filter contacts for merchant
        {
            "$match": {
                "indicator": "contacts",
                # "merchantId": "34137234-52fe-430c-a97d-df3e16525e71",
                "status": "active"
            }
        },

        # 2️⃣ Extract needed fields
        {
            "$project": {
                "_id": 1,
                "name": "$data.field-1741774547654-ngd30kdcz",
                "phone": "$data.field-1741778098761-w10f6zg6y",
                "email": "$data.field-1741774690043-v7jylsjj2",
                "createdAt": "$metadata.createdAt",
                "createdBy": "$metadata.createdBy"
            }
        },

        # 3️⃣ Normalize fields (name / phone / email)
        {
            "$project": {
                "fields": [
                    {"k": "name", "v": "$name"},
                    {"k": "phone", "v": "$phone"},
                    {"k": "email", "v": "$email"}
                ],
                "contactId": "$_id",
                "createdAt": 1,
                "createdBy": 1
            }
        },

        # 4️⃣ Unwind each field
        {"$unwind": "$fields"},

        # 5️⃣ Ignore null values
        {
            "$match": {
                "fields.v": {"$ne": None}
            }
        },

        # 6️⃣ Join users collection (creator info)
        {
            "$lookup": {
                "from": "users",
                "localField": "createdBy",
                "foreignField": "firebaseId",
                "as": "creator"
            }
        },
        {
            "$unwind": {
                "path": "$creator",
                "preserveNullAndEmptyArrays": True
            }
        },

        # 7️⃣ Group duplicates
        {
            "$group": {
                "_id": {
                    "field": "$fields.k",
                    "value": "$fields.v"
                },
                "contacts": {
                    "$push": {
                        "contactId": "$contactId",
                        "createdAt": "$createdAt",
                        "ownerName": "$creator.displayName",
                        "ownerEmail": "$creator.email"
                    }
                },
                "count": {"$sum": 1}
            }
        },

        # 8️⃣ Only duplicates
        {
            "$match": {
                "count": {"$gt": 1}
            }
        },

        # 9️⃣ Sort for readability
        {
            "$sort": {
                "_id.field": 1,
                "count": -1
            }
        }
    ]

    cursor = prop_db.formdatas.aggregate(pipeline)
    results = []

    async for doc in cursor:
        results.append({
            "field": doc["_id"]["field"],
            "value": doc["_id"]["value"],
            "count": doc["count"],
            "contacts": [
                {
                    "contactUrl": f"https://prop360.pro/dashboard/forms/contacts/{str(c['contactId'])}",
                    "createdAt": c["createdAt"],
                    "ownerName": c.get("ownerName"),
                    "ownerEmail": c.get("ownerEmail")
                }
                for c in doc["contacts"]
            ]
        })

    return {"duplicates": results}

@fastapi_app.post("/utilities/activity/client-messages")
async def activity_client_messages(
    date: str = Body(...),
    prompt: str = Body(...),
    merchantId: str = Body(...)
):
    try:
        query_date = datetime.fromisoformat(date.replace("Z", "+00:00"))
        pipeline = [
            {
                "$match": {
                    "indicator": "custom-wyey07pb7",
                    "$or": [
                        {"sharedWithMerchants": merchantId},
                        {"merchantId": merchantId}
                    ],
                    "data.field-1763667758197-dg5h28foy": {
                        "$in": [None, "", "Ready to Review"]
                    }
                }
            },
            {
                "$addFields": {
                    "parsedDate": {
                        "$dateFromString": {"dateString": "$data.field-1760213127501-vd61epis6"}
                    }
                }
            },
            {
                "$match": {
                    "parsedDate": {"$gte": query_date}
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "activityDescription": "$data.field-1760213212062-ask5v2fuy"
                }
            }
        ]

        cursor = prop_db.formdatas.aggregate(pipeline)
        results = []

        async for doc in cursor:
            raw_description = doc.get("activityDescription")
            activity_description = clean_activity_description(raw_description)

            # AI receives placeholders instead of real data
            openai_prompt = (
                "MAIN INSTRUCTIONS:\n"
                f"{prompt}\n\n"

                "WORK DONE RELATED TO PROPERTY:\n"
                f"{activity_description}\n\n"

                "STRICT FACTUAL CONSTRAINTS (HIGHEST PRIORITY):\n"
                "- Use ONLY the information explicitly provided in WORK DONE RELATED TO PROPERTY.\n"
                "- Do NOT add, assume, infer, or invent any additional information.\n"
                "- Do NOT add address, dates, explanations, or context unless explicitly stated.\n"
                "- Do NOT introduce new labels like 'Address:', 'Location:', etc.\n"
                "- If information is missing, do NOT fill it.\n\n"

                "- USE PLACEHOLDERS ABSOLUTELY:\n"
                "  * Always write {{client_name}} when referring to the client.\n"
                "  * Always write {{property_name}} when referring to the property.\n"
                "  * DO NOT EVER replace these placeholders with real names from the activity description.\n"
                "  * Ignore any names, emails, or phone numbers in the activity description.\n"
                "  * The message must start exactly with:\n\n"
                "      Merhaba {{client_name}},\n"
                "      {{property_name}} ile ilgili sizi bilgilendirmek isterim.\n\n"

                "- PARAGRAPH & LINE BREAK RULES (VERY IMPORTANT):\n"
                "  * After the opening line, each piece of information must start on a new line or paragraph.\n"
                "  * Maintain clear separation between different points.\n"
                "  * The closing and contact information must also be on a separate paragraph.\n"
                "  * Avoid running multiple ideas in a single line.\n\n"

                "STYLE & OUTPUT REQUIREMENTS:\n"
                "- Follow all formatting and writing requirements from MAIN INSTRUCTIONS above.\n"
                "- The message should look exactly like it is written by Kosta Arslanoğlu but grammatically correct and coherent.\n"
                "- The message must be formal, polite, simple, and professional.\n"
            )

            generated_text = generate_text_with_model(
                openai_prompt,
                model_name="gpt-4o",
                temperature=0.3
            )

            # update DB
            await prop_db.formdatas.update_one(
                {"_id": ObjectId(doc["_id"])},
                {"$set": {
                    "data.field-1762159054336-n6b4ihv37": generated_text,
                    "data.field-1763667758197-dg5h28foy": "Ready to Review"
                }}
            )

            results.append({
                "id": str(doc["_id"]),
                "activityDescription": doc.get("activityDescription"),
                "generatedMessage": generated_text
            })

        return {"processed": results, "count": len(results)}

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

@fastapi_app.post("/utilities/activity/send-emails")
async def send_activity_emails(merchantId: str = Body(...), date: str = Body(...)):
    """
    Send activity update emails to clients whose records are marked 'Ready to Send'.
    Now handles multiple client/property pairs in a single document.
    Substitutes {{client_name}} and {{property_name}} placeholders in email message.
    """
    try:
        query_date = datetime.fromisoformat(date.replace("Z", "+00:00"))

        pipeline = [
            {
                "$match": {
                    "$or": [
                        {"merchantId": merchantId},
                        {"sharedWithMerchants": merchantId}
                    ],
                    "indicator": "custom-wyey07pb7",
                    "data.field-1763667758197-dg5h28foy": "Ready to Send"
                }
            },
            {
                "$addFields": {
                    "parsedDate": {
                        "$dateFromString": {
                            "dateString": "$data.field-1760213127501-vd61epis6"
                        }
                    }
                }
            },
            {
                "$match": {
                    "parsedDate": {"$gte": query_date}
                }
            },
            {
                "$project": {
                    "_id": 1,
                    "emailMessage": "$data.field-1762159054336-n6b4ihv37",

                    # All client/property pairs
                    "client1": "$data.field-1760213170764-fhjgcg5u0",
                    "property1": "$data.field-1760213192233-byk1fbajy",
                    "client2": "$data.field-1762112354057-0rwwvsbo0",
                    "property2": "$data.field-1762112936496-lcg46gwiy",
                    "client3": "$data.field-1762112414711-wp3hdmt1n",
                    "property3": "$data.field-1762112987608-45lv27qbc",
                    "client4": "$data.field-1764147273289-bqudbub97",
                    "property4": "$data.field-1764147281268-oqtfditkd",
                    "client5": "$data.field-1764147276663-da6q4ymmr",
                    "property5": "$data.field-1764147283488-svx61v7j3",
                    "client6": "$data.field-1764147278883-5oxys6rmc",
                    "property6": "$data.field-1764147285842-qbxk0iz1e",
                }
            }
        ]

        cursor = prop_db.formdatas.aggregate(pipeline)
        results = []
        documents_count = 0
        sent_count = 0

        async for doc in cursor:
            email_message_template = doc.get("emailMessage")
            if not email_message_template:
                results.append({
                    "id": str(doc["_id"]),
                    "status": "Skipped: missing email content"
                })
                continue

            email_sent_for_doc = False

            # Iterate over all client/property pairs
            for i in range(1, 7):
                client_name = doc.get(f"client{i}")
                property_name = doc.get(f"property{i}")
                pid = None

                if not client_name or not property_name:
                    continue

                # Extract PID if exists
                if "|" in client_name:
                    pid = client_name.split("|")[-1].strip()

                if not pid:
                    continue

                try:
                    pid_float = float(pid)
                    contact_doc = await prop_db.formdatas.find_one({"pid": pid_float})
                    emailAddr = contact_doc.get("data", {}).get("field-1741774690043-v7jylsjj2")
                except Exception:
                    emailAddr = None

                if not emailAddr:
                    emailAddr = "ka@investgreece.gr"

                client_display_name = client_name.split("|")[0].strip()
                property_display_name = property_name.split("|")[0].strip()

                # Substitute placeholders
                email_text = email_message_template.replace("{{client_name}}", client_display_name)
                email_text = email_text.replace("{{property_name}}", property_display_name)

                # Send email
                try:
                    send_email(
                        to=emailAddr,
                        subject="Activity update for Your Property",
                        body=email_text
                    )
                    email_sent_for_doc = True
                    sent_count += 1
                except Exception as e:
                    results.append({
                        "id": str(doc["_id"]),
                        "email": emailAddr,
                        "client": client_name,
                        "property": property_name,
                        "status": f"Failed to send email: {e}"
                    })
                    continue

                results.append({
                    "id": str(doc["_id"]),
                    "email": emailAddr,
                    "client": client_name,
                    "property": property_name,
                    "status": "Email sent",
                    "messagePreview": email_text[:120]
                })

            # Step 5: Update status once per document
            if email_sent_for_doc:
                await prop_db.formdatas.update_one(
                    {"_id": ObjectId(doc["_id"])},
                    {"$set": {"data.field-1763667758197-dg5h28foy": "Sent"}}
                )
                documents_count += 1

        return {"processed": results, "sent_count": sent_count, "documents_count": documents_count}

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


# Save a prompt
@fastapi_app.post("/utilities/prompts/save")
async def save_prompt(prompt_id: str = Body(...), prompt_text: str = Body(...)):
    """
    Save a prompt with a unique identifier.
    - prompt_id: a string identifier for the prompt (e.g., "client_message_form")
    - prompt_text: the actual text of the prompt
    """
    try:
        # Upsert: insert new or update existing
        result = await db.prompts.update_one(
            {"prompt_id": prompt_id},
            {"$set": {
                "prompt_text": prompt_text,
                "updated_at": datetime.utcnow()
            }},
            upsert=True
        )

        return {"success": True, "matched_count": result.matched_count, "modified_count": result.modified_count}

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


# Fetch a prompt
@fastapi_app.get("/utilities/prompts/get")
async def get_prompt(prompt_id: str):
    """
    Fetch a saved prompt by its identifier.
    - prompt_id: string identifier of the prompt
    """
    try:
        doc = await db.prompts.find_one({"prompt_id": prompt_id})
        if not doc:
            return {"error": "Prompt not found"}

        return {"prompt_id": doc["prompt_id"], "prompt_text": doc["prompt_text"], "updated_at": doc.get("updated_at")}

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@fastapi_app.get("/utilities/entities/search")
async def search_entities_endpoint(
    entity_type: str = Query(..., alias="type"),
    q: str = Query("", min_length=0),
    limit: int = Query(15, ge=1, le=50),
):
    """Search Property/Contact/Timetable/Cashflow by ObjectId, PID, or name/title."""
    try:
        normalized_type = (entity_type or "").strip().lower()
        if normalized_type not in ENTITY_TYPE_INDICATORS:
            return {
                "error": "type must be 'property', 'contact', 'timetable', or 'cashflow'."
            }

        query_text = (q or "").strip()
        if not query_text:
            return {"data": []}

        data = await search_entities(prop_db, normalized_type, query_text, limit)
        return {"data": data}
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@fastapi_app.post("/utilities/entities/unshare")
async def unshare_entity_endpoint(payload: dict = Body(...)):
    """Clear sharedWithMerchants and sharedWith on one entity."""
    try:
        entity_type = (payload.get("type") or payload.get("shareType") or "").strip().lower()
        mongo_id = payload.get("mongoId")
        pid = payload.get("pid")

        result = await unshare_entity(
            prop_db,
            entity_type=entity_type,
            mongo_id=mongo_id,
            pid=pid,
        )
        return result
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


# Property form field IDs used when sharing / unsharing properties
PROPERTY_FIELD_CITY = "field-1744021694415-n0vk8fy4r"
PROPERTY_FIELD_DIVISION = "field-1756930628075-gz12s60tm"
PROPERTY_FIELD_PROPERTY_MANAGEMENT = "field-1755111553916-v22m48g2z"
PROPERTY_FIELD_TAX_MANAGEMENT = "field-1755111569931-9w4h1a56v"
PROPERTY_FIELD_PURCHASING_DATE = "field-1756463495411-vnfjwsqhj"
PROPERTY_FIELD_LEASE_STATUS = "field-1755532100559-yescnov3v"
PROPERTY_FIELD_INSURANCE_STATUS = "field-1756930843498-ei8u0xcy8"
PROPERTY_FIELD_SHARING_STATUS = "field-1796845985963-ehoq6fr6b"


def _normalize_filter_list(value) -> list[str]:
    """Normalize a filter value to a cleaned list of non-empty strings."""
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    return [str(v).strip() for v in value if v is not None and str(v).strip()]


def _build_property_share_filter(filters: dict, source_merchant_id: str | None = None) -> dict:
    """
    Build a Mongo filter for properties share/unshare.

    Empty / unset filters have no effect. Selected filters are AND-combined.
    """
    filters = filters or {}
    prop_filter: dict = {"indicator": "properties"}
    if source_merchant_id:
        prop_filter["merchantId"] = source_merchant_id

    and_conditions: list[dict] = []

    # Top-level formdatas.isPublic (boolean in Prop360). Also accept legacy
    # "published" key and string/int variants that appear in some docs.
    is_public = filters.get("isPublic", filters.get("published"))
    want_public = None
    if isinstance(is_public, bool):
        want_public = is_public
    elif isinstance(is_public, (int, float)) and is_public in (0, 1):
        want_public = bool(is_public)
    elif isinstance(is_public, str) and is_public.strip().lower() in ("true", "false"):
        want_public = is_public.strip().lower() == "true"
    if want_public is True:
        and_conditions.append({"isPublic": {"$in": [True, "true", 1]}})
    elif want_public is False:
        and_conditions.append({"isPublic": {"$in": [False, "false", 0]}})

    created_by_mode = (filters.get("createdByMode") or "").strip()
    if created_by_mode == "api":
        and_conditions.append({"metadata.createdBy": {"$regex": "^api-"}})
    elif created_by_mode == "owners":
        owner_ids = _normalize_filter_list(filters.get("createdByOwnerIds"))
        if owner_ids:
            and_conditions.append({"metadata.createdBy": {"$in": owner_ids}})

    cities = _normalize_filter_list(filters.get("cities") or filters.get("city"))
    if cities:
        and_conditions.append({f"data.{PROPERTY_FIELD_CITY}": {"$in": cities}})

    division = filters.get("division")
    if isinstance(division, str) and division.strip():
        and_conditions.append({f"data.{PROPERTY_FIELD_DIVISION}": division.strip()})

    yes_no_fields = {
        "propertyManagement": PROPERTY_FIELD_PROPERTY_MANAGEMENT,
        "taxManagement": PROPERTY_FIELD_TAX_MANAGEMENT,
    }
    for key, field_id in yes_no_fields.items():
        value = filters.get(key)
        if isinstance(value, str) and value.strip() in ("Yes", "No"):
            and_conditions.append({f"data.{field_id}": value.strip()})

    insurance_status = filters.get("insuranceStatus")
    if isinstance(insurance_status, str) and insurance_status.strip() in (
        "Insured",
        "Not Insured",
    ):
        and_conditions.append(
            {f"data.{PROPERTY_FIELD_INSURANCE_STATUS}": insurance_status.strip()}
        )

    sharing_status = filters.get("sharingStatus")
    if isinstance(sharing_status, str) and sharing_status.strip() in (
        "will be Shared",
        "will NOT be Shared",
    ):
        and_conditions.append(
            {f"data.{PROPERTY_FIELD_SHARING_STATUS}": sharing_status.strip()}
        )

    lease_status = filters.get("leaseStatus")
    if isinstance(lease_status, str) and lease_status.strip():
        and_conditions.append(
            {f"data.{PROPERTY_FIELD_LEASE_STATUS}": lease_status.strip()}
        )

    purchasing_date_mode = (filters.get("purchasingDateMode") or "").strip()
    purchasing_field = f"data.{PROPERTY_FIELD_PURCHASING_DATE}"
    if purchasing_date_mode == "empty":
        and_conditions.append(
            {
                "$or": [
                    {purchasing_field: {"$exists": False}},
                    {purchasing_field: None},
                    {purchasing_field: ""},
                ]
            }
        )
    elif purchasing_date_mode == "notEmpty":
        and_conditions.append(
            {purchasing_field: {"$exists": True, "$nin": [None, ""]}}
        )
    elif purchasing_date_mode == "range":
        date_cond: dict = {}
        after = filters.get("purchasingDateAfter")
        before = filters.get("purchasingDateBefore")
        if isinstance(after, str) and after.strip():
            date_cond["$gte"] = after.strip()[:10]
        if isinstance(before, str) and before.strip():
            date_cond["$lte"] = before.strip()[:10]
        if date_cond:
            and_conditions.append({purchasing_field: date_cond})

    if and_conditions:
        prop_filter["$and"] = and_conditions

    return prop_filter


@fastapi_app.post("/properties/add")
async def add_properties(payload: dict):
    """
    Add shared merchant access to properties.

    Steps:
    - Get source merchant by email → get merchantId
    - Get all target merchants by email → extract their merchantIds
    - Filter properties by indicator, merchantId, and optional field filters
    - Add target merchantIds into `sharedWithMerchants`
    """
    try:
        source_email = payload.get("sourceMerchantEmail")
        target_emails = payload.get("targetMerchantEmails", [])
        filters = payload.get("filters", {}) or {}

        if not source_email or not target_emails:
            return {"error": "Source merchant email and target merchant emails are required."}

        users_col = prop_db.users

        # -------------------------------------
        # Fetch source merchant
        # -------------------------------------
        source_merchant = await users_col.find_one({"email": source_email})

        if not source_merchant:
            return {"error": "Source merchant not found."}

        source_merchant_id = source_merchant.get("merchantId")
        if not source_merchant_id:
            return {"error": "Source merchant does not have merchantId."}

        # -------------------------------------
        # Fetch target merchants
        # -------------------------------------
        target_cursor = users_col.find({"email": {"$in": target_emails}})
        target_merchants = await target_cursor.to_list(length=None)

        if not target_merchants:
            return {"error": "No target merchants found for provided emails."}

        target_merchant_ids = [
            m.get("merchantId")
            for m in target_merchants
            if m.get("merchantId")
        ]

        if not target_merchant_ids:
            return {"error": "Target merchants do not have merchantId fields."}

        # -------------------------------------
        # Build property filter
        # -------------------------------------
        prop_filter = _build_property_share_filter(filters, source_merchant_id)
        properties_col = prop_db.formdatas

        # -------------------------------------
        # Query properties to update
        # -------------------------------------
        props_cursor = properties_col.find(prop_filter)
        properties = await props_cursor.to_list(length=None)

        if not properties:
            return {
                "message": "No properties matched the given filters.",
                "updated": 0
            }

        # -------------------------------------
        # Update properties (add merchant IDs)
        # -------------------------------------
        result = await properties_col.update_many(
            prop_filter,
            {
                "$addToSet": {
                    "sharedWithMerchants": {"$each": target_merchant_ids}
                }
            }
        )

        return {
            "message": "Properties updated successfully.",
            "updated": result.modified_count,
            "sourceMerchantId": source_merchant_id,
            "targetMerchantIds": target_merchant_ids,
            "filtersApplied": prop_filter
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@fastapi_app.post("/properties/delete")
async def delete_properties(payload: dict):
    """
    Remove shared merchant access from properties.

    Steps:
    - (Optional) Get source merchant by email → merchantId
    - Get all target merchants by email → extract their merchantIds
    - Filter properties by indicator, merchantId (if provided), and optional field filters
    - Remove target merchantIds from `sharedWithMerchants`
    """
    try:
        source_email = payload.get("sourceMerchantEmail")
        target_emails = payload.get("targetMerchantEmails", [])
        filters = payload.get("filters", {}) or {}

        if not target_emails:
            return {"error": "Target merchant emails are required."}

        users_col = prop_db.users

        # -------------------------------------
        # Fetch source merchant (optional)
        # -------------------------------------
        source_merchant_id = None

        if source_email:
            source_merchant = await users_col.find_one({"email": source_email})

            if not source_merchant:
                return {"error": "Source merchant not found."}

            source_merchant_id = source_merchant.get("merchantId")
            if not source_merchant_id:
                return {"error": "Source merchant does not have merchantId."}

        # -------------------------------------
        # Fetch target merchants
        # -------------------------------------
        target_cursor = users_col.find({"email": {"$in": target_emails}})
        target_merchants = await target_cursor.to_list(length=None)

        if not target_merchants:
            return {"error": "No target merchants found for provided emails."}

        target_merchant_ids = [
            m.get("merchantId")
            for m in target_merchants
            if m.get("merchantId")
        ]

        if not target_merchant_ids:
            return {"error": "Target merchants do not have merchantId fields."}

        # -------------------------------------
        # Build property filter
        # -------------------------------------
        prop_filter = _build_property_share_filter(filters, source_merchant_id)
        properties_col = prop_db.formdatas

        # -------------------------------------
        # Query properties to update
        # -------------------------------------
        props_cursor = properties_col.find(prop_filter)
        properties = await props_cursor.to_list(length=None)

        if not properties:
            return {
                "message": "No properties matched the given filters.",
                "updated": 0
            }

        # -------------------------------------
        # Update properties (remove merchant IDs)
        # -------------------------------------
        result = await properties_col.update_many(
            prop_filter,
            {
                "$pull": {
                    "sharedWithMerchants": {"$in": target_merchant_ids}
                }
            }
        )

        return {
            "message": "Properties updated successfully (deleted access).",
            "updated": result.modified_count,
            "sourceMerchantId": source_merchant_id,
            "removedMerchantIds": target_merchant_ids,
            "filtersApplied": prop_filter
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

def _serialize_recurrent_schedule(doc: dict | None) -> dict | None:
    if not doc:
        return None
    out = {k: v for k, v in doc.items() if k != "_id"}
    out["id"] = str(doc["_id"])
    for key in ("createdAt", "updatedAt", "lastRunAt"):
        val = out.get(key)
        if isinstance(val, datetime):
            out[key] = val.isoformat() + "Z"
    generated = out.get("generated") or []
    serialized_generated = []
    for entry in generated:
        item = dict(entry)
        created = item.get("createdAt")
        if isinstance(created, datetime):
            item["createdAt"] = created.isoformat() + "Z"
        serialized_generated.append(item)
    out["generated"] = serialized_generated
    return out


@fastapi_app.get("/contacts/search")
async def search_contacts_endpoint(
    q: str = Query("", min_length=0),
    limit: int = Query(15, ge=1, le=50),
):
    query_text = (q or "").strip()
    if len(query_text) < 2:
        return {"data": []}
    data = await search_contacts(prop_db, query_text, limit)
    return {"data": data}


@fastapi_app.get("/properties/search")
async def search_properties_endpoint(
    q: str = Query("", min_length=0),
    limit: int = Query(15, ge=1, le=50),
):
    query_text = (q or "").strip()
    if len(query_text) < 2:
        return {"data": []}
    data = await search_properties(prop_db, query_text, limit)
    return {"data": data}


@fastapi_app.get("/recurrent-accruals/document-types")
async def list_recurrent_accrual_document_types():
    return {
        "documentTypes": ACCRUAL_DOCUMENT_TYPES,
        "trxDescriptions": TRX_DESCRIPTIONS,
    }


@fastapi_app.post("/recurrent-accruals")
async def create_recurrent_accrual_schedule(payload: dict = Body(...)):
    contact = payload.get("contact") or {}
    properties = payload.get("properties") or []
    document_type = (payload.get("documentType") or "").strip()
    trx_description = (payload.get("trxDescription") or "").strip()
    notes = (payload.get("notes") or "").strip()
    amount = payload.get("amount")
    annual_increment = payload.get("annualIncrementPercent")
    frequency = (payload.get("frequency") or "").strip()
    start_date = (payload.get("startDate") or "").strip()
    end_date = (payload.get("endDate") or "").strip() or None

    if not contact.get("pid") or not contact.get("label"):
        raise HTTPException(status_code=400, detail="Property owner contact is required.")
    if not properties:
        raise HTTPException(status_code=400, detail="At least one property is required.")
    if document_type not in ACCRUAL_DOCUMENT_TYPES:
        raise HTTPException(status_code=400, detail="Invalid document type.")
    if trx_description not in TRX_DESCRIPTIONS:
        raise HTTPException(status_code=400, detail="Invalid Trx Description.")
    if frequency not in FREQUENCIES:
        raise HTTPException(status_code=400, detail="Invalid frequency.")
    try:
        amount_f = float(amount)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Amount must be a number.")
    if amount_f <= 0:
        raise HTTPException(status_code=400, detail="Amount must be greater than zero.")
    if not start_date:
        raise HTTPException(status_code=400, detail="startDate is required.")

    annual_increment_f = 0.0
    if annual_increment is not None and str(annual_increment).strip() != "":
        try:
            annual_increment_f = float(annual_increment)
        except (TypeError, ValueError):
            raise HTTPException(
                status_code=400, detail="Annual increment percent must be a number."
            )
        if annual_increment_f < 0:
            raise HTTPException(
                status_code=400, detail="Annual increment percent cannot be negative."
            )

    norm_properties = []
    for prop in properties:
        pid = str(prop.get("pid", "")).strip()
        label = (prop.get("label") or "").strip()
        if not pid or not label:
            raise HTTPException(status_code=400, detail="Each property needs pid and label.")
        norm_properties.append({"pid": pid, "label": label})

    now = datetime.utcnow()
    doc = {
        "status": "active",
        "contact": {
            "pid": str(contact["pid"]),
            "label": str(contact["label"]).strip(),
        },
        "properties": norm_properties,
        "documentType": document_type,
        "trxDescription": trx_description,
        "notes": notes,
        "amount": amount_f,
        "annualIncrementPercent": annual_increment_f,
        "frequency": frequency,
        "startDate": start_date[:10],
        "endDate": end_date[:10] if end_date else None,
        "nextDueDate": start_date[:10],
        "lastRunAt": None,
        "createdAt": now,
        "updatedAt": now,
        "generated": [],
    }
    schedules = prop_db[SCHEDULES_COLLECTION]
    result = await schedules.insert_one(doc)
    created = await schedules.find_one({"_id": result.inserted_id})

    # Create any periods that are already due (including first accrual = today).
    immediate = await process_one_schedule(prop_db, created)
    created = await schedules.find_one({"_id": result.inserted_id})

    return {
        "schedule": _serialize_recurrent_schedule(created),
        "immediate": immediate,
    }


@fastapi_app.get("/recurrent-accruals")
async def list_recurrent_accrual_schedules(
    ownerPid: str = Query("", alias="ownerPid"),
):
    filt: dict[str, Any] = {}
    owner_pid = (ownerPid or "").strip()
    if owner_pid:
        filt["contact.pid"] = owner_pid

    cursor = prop_db[SCHEDULES_COLLECTION].find(filt).sort("createdAt", -1)
    schedules = []
    async for doc in cursor:
        schedules.append(_serialize_recurrent_schedule(doc))
    return {"schedules": schedules}


@fastapi_app.get("/recurrent-accruals/export")
async def export_recurrent_accrual_schedules(
    ownerPid: str = Query("", alias="ownerPid"),
):
    filt: dict[str, Any] = {}
    owner_pid = (ownerPid or "").strip()
    if owner_pid:
        filt["contact.pid"] = owner_pid

    cursor = prop_db[SCHEDULES_COLLECTION].find(filt).sort("createdAt", -1)
    schedules = []
    async for doc in cursor:
        schedules.append(_serialize_recurrent_schedule(doc))

    excel_bytes = build_schedules_excel(schedules)
    filename = "recurrent-accruals-report.xlsx"
    return StreamingResponse(
        io.BytesIO(excel_bytes),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@fastapi_app.get("/recurrent-accruals/{schedule_id}")
async def get_recurrent_accrual_schedule(schedule_id: str):
    try:
        oid = ObjectId(schedule_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid schedule id.")
    doc = await prop_db[SCHEDULES_COLLECTION].find_one({"_id": oid})
    if not doc:
        raise HTTPException(status_code=404, detail="Schedule not found.")
    return {"schedule": _serialize_recurrent_schedule(doc)}


@fastapi_app.patch("/recurrent-accruals/{schedule_id}")
async def update_recurrent_accrual_schedule(
    schedule_id: str,
    payload: dict = Body(...),
):
    try:
        oid = ObjectId(schedule_id)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid schedule id.")

    schedules = prop_db[SCHEDULES_COLLECTION]
    doc = await schedules.find_one({"_id": oid})
    if not doc:
        raise HTTPException(status_code=404, detail="Schedule not found.")

    updates: dict[str, Any] = {"updatedAt": datetime.utcnow()}
    status = payload.get("status")
    if status is not None:
        if status not in SCHEDULE_STATUSES:
            raise HTTPException(status_code=400, detail="Invalid status.")
        updates["status"] = status

    if payload.get("amount") is not None:
        try:
            amount_f = float(payload["amount"])
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Amount must be a number.")
        if amount_f <= 0:
            raise HTTPException(status_code=400, detail="Amount must be greater than zero.")
        updates["amount"] = amount_f
    if payload.get("endDate") is not None:
        end_raw = (payload.get("endDate") or "").strip()
        updates["endDate"] = end_raw[:10] if end_raw else None

    await schedules.update_one({"_id": oid}, {"$set": updates})
    updated = await schedules.find_one({"_id": oid})
    return {"schedule": _serialize_recurrent_schedule(updated)}

# Contact form field IDs used when sharing / unsharing contacts
CONTACT_FIELD_SEARCH_FOR_PROPERTY = "field-1763539699080-ku2jwh8je"
CONTACT_FIELD_DOES_HE_HAVE_PROPERTY = "field-1760945578087-1d922hj0e"
CONTACT_FIELD_TAX_CLIENT = "field-1788724202370-9zqknqsz0"
CONTACT_FIELD_INSURANCE_CUSTOMER = "field-1788724205795-2qhb07l8p"
CONTACT_FIELD_RENTAL_CUSTOMER = "field-1788724209365-n06ya41c4"
CONTACT_FIELD_MANAGEMENT_CLIENT = "field-1788724213248-tt29cb8og"
CONTACT_FIELD_CONTACT_TYPE = "field-1791104173058-f31hdqyts"
CONTACT_FIELD_LEAD_ROLE = "field-1774946423103-f6s52ediy"
CONTACT_FIELD_ENTRY_TYPE = "field-1741778607900-agpsipbof"


def _build_contact_share_filter(filters: dict, source_merchant_id: str | None = None) -> dict:
    """
    Build a Mongo filter for contacts share/unshare.

    Empty / unset filters have no effect. Selected filters are AND-combined.
    """
    contacts_filter: dict = {"indicator": "contacts"}
    if source_merchant_id:
        contacts_filter["merchantId"] = source_merchant_id

    and_conditions: list[dict] = []

    yes_no_fields = {
        "searchForProperty": CONTACT_FIELD_SEARCH_FOR_PROPERTY,
        "doesHeHaveProperty": CONTACT_FIELD_DOES_HE_HAVE_PROPERTY,
        "taxClient": CONTACT_FIELD_TAX_CLIENT,
        "insuranceCustomer": CONTACT_FIELD_INSURANCE_CUSTOMER,
        "rentalCustomer": CONTACT_FIELD_RENTAL_CUSTOMER,
        "managementClient": CONTACT_FIELD_MANAGEMENT_CLIENT,
    }
    for key, field_id in yes_no_fields.items():
        value = filters.get(key)
        if isinstance(value, str) and value.strip() in ("Yes", "No"):
            and_conditions.append({f"data.{field_id}": value.strip()})

    multi_select_fields = {
        "contactTypes": CONTACT_FIELD_CONTACT_TYPE,
        "leadRoles": CONTACT_FIELD_LEAD_ROLE,
        "entryTypes": CONTACT_FIELD_ENTRY_TYPE,
    }
    for key, field_id in multi_select_fields.items():
        values = _normalize_filter_list(filters.get(key))
        if values:
            and_conditions.append({f"data.{field_id}": {"$in": values}})

    if and_conditions:
        contacts_filter["$and"] = and_conditions

    return contacts_filter


@fastapi_app.post("/contacts/add")
async def add_contacts(payload: dict):
    """
    Add shared merchant access to contacts.

    Steps:
    - Get source merchant by email → merchantId
    - Get target merchants by email → merchantIds
    - Filter contacts by indicator, merchantId, and optional field filters
    - Add target merchantIds to sharedWithMerchants
    """
    try:
        source_email = payload.get("sourceMerchantEmail")
        target_emails = payload.get("targetMerchantEmails", [])
        filters = payload.get("filters", {}) or {}

        if not source_email or not target_emails:
            return {"error": "Source merchant email and target merchant emails are required."}

        users_col = prop_db.users

        # -------------------------------------
        # Fetch source merchant
        # -------------------------------------
        source_merchant = await users_col.find_one({"email": source_email})

        if not source_merchant:
            return {"error": "Source merchant not found."}

        source_merchant_id = source_merchant.get("merchantId")
        if not source_merchant_id:
            return {"error": "Source merchant does not have merchantId."}

        # -------------------------------------
        # Fetch target merchants
        # -------------------------------------
        target_cursor = users_col.find({"email": {"$in": target_emails}})
        target_merchants = await target_cursor.to_list(length=None)

        if not target_merchants:
            return {"error": "No target merchants found for provided emails."}

        target_merchant_ids = [
            m.get("merchantId") for m in target_merchants if m.get("merchantId")
        ]

        if not target_merchant_ids:
            return {"error": "Target merchants do not have merchantId fields."}

        # -------------------------------------
        # Build contacts filter
        # -------------------------------------
        contacts_filter = _build_contact_share_filter(filters, source_merchant_id)
        contacts_col = prop_db.formdatas

        # -------------------------------------
        # Query contacts to update
        # -------------------------------------
        contacts_cursor = contacts_col.find(contacts_filter)
        contacts = await contacts_cursor.to_list(length=None)

        if not contacts:
            return {
                "message": "No contacts matched the given filters.",
                "updated": 0
            }

        # -------------------------------------
        # Update matched contacts
        # -------------------------------------
        result = await contacts_col.update_many(
            contacts_filter,
            {
                "$addToSet": {
                    "sharedWithMerchants": {"$each": target_merchant_ids}
                }
            }
        )

        return {
            "message": "Contacts updated successfully.",
            "updated": result.modified_count,
            "sourceMerchantId": source_merchant_id,
            "targetMerchantIds": target_merchant_ids,
            "filtersApplied": contacts_filter
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

@fastapi_app.post("/contacts/delete")
async def delete_contacts(payload: dict):
    """
    Remove shared merchant access from contacts.

    Steps:
    - Get source merchant by email → merchantId
    - Get target merchants by email → merchantIds
    - Filter contacts by indicator, optional merchantId, and optional field filters
    - Remove target merchantIds from sharedWithMerchants
    """
    try:
        source_email = payload.get("sourceMerchantEmail")
        target_emails = payload.get("targetMerchantEmails", [])
        filters = payload.get("filters", {}) or {}

        if not target_emails:
            return {"error": "Target merchant emails are required."}

        users_col = prop_db.users

        # -------------------------------------
        # Fetch source merchant
        # -------------------------------------
        source_merchant_id = None

        if source_email:
            source_merchant = await users_col.find_one({"email": source_email})

            if not source_merchant:
                return {"error": "Source merchant not found."}

            source_merchant_id = source_merchant.get("merchantId")
            if not source_merchant_id:
                return {"error": "Source merchant does not have merchantId."}
        # -------------------------------------
        # Fetch target merchants
        # -------------------------------------
        target_merchants = await users_col.find(
            {"email": {"$in": target_emails}}
        ).to_list(length=None)

        if not target_merchants:
            return {"error": "No target merchants found for provided emails."}

        target_merchant_ids = [
            m.get("merchantId") for m in target_merchants if m.get("merchantId")
        ]

        if not target_merchant_ids:
            return {"error": "Target merchants do not have merchantId fields."}

        # -------------------------------------
        # Build contacts filter
        # -------------------------------------
        contacts_filter = _build_contact_share_filter(filters, source_merchant_id)
        contacts_col = prop_db.formdatas

        # -------------------------------------
        # Query contacts to update
        # -------------------------------------
        contacts = await contacts_col.find(contacts_filter).to_list(length=None)
        if not contacts:
            return {
                "message": "No contacts matched the given filters.",
                "updated": 0
            }

        # -------------------------------------
        # Remove merchant IDs
        # -------------------------------------
        result = await contacts_col.update_many(
            contacts_filter,
            {"$pull": {"sharedWithMerchants": {"$in": target_merchant_ids}}}
        )

        return {
            "message": "Contacts updated successfully (deleted access).",
            "updated": result.modified_count,
            "sourceMerchantId": source_merchant_id,
            "targetMerchantIdsRemoved": target_merchant_ids,
            "filtersApplied": contacts_filter
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

@fastapi_app.post("/timetables/add")
async def add_timetables(payload: dict):
    """
    Add shared merchant access to timetables.

    Steps:
    - Get source merchant by email → merchantId
    - Get target merchants by email → merchantIds
    - Fetch timetables where:
        indicator = "timetables"
        merchantId = source merchantId
    - Add target merchantIds to sharedWithMerchants
    """
    try:
        source_email = payload.get("sourceMerchantEmail")
        target_emails = payload.get("targetMerchantEmails", [])

        if not source_email or not target_emails:
            return {
                "error": "Source merchant email and target merchant emails are required."
            }

        users_col = prop_db.users

        # -------------------------------------
        # Fetch source merchant
        # -------------------------------------
        source_merchant = await users_col.find_one({"email": source_email})

        if not source_merchant:
            return {"error": "Source merchant not found."}

        source_merchant_id = source_merchant.get("merchantId")
        if not source_merchant_id:
            return {"error": "Source merchant does not have merchantId."}

        # -------------------------------------
        # Fetch target merchants
        # -------------------------------------
        target_cursor = users_col.find({"email": {"$in": target_emails}})
        target_merchants = await target_cursor.to_list(length=None)

        if not target_merchants:
            return {"error": "No target merchants found for provided emails."}

        target_merchant_ids = [
            m.get("merchantId") for m in target_merchants if m.get("merchantId")
        ]

        if not target_merchant_ids:
            return {"error": "Target merchants do not have merchantId fields."}

        timetables_col = prop_db.formdatas

        # -------------------------------------
        # Timetables filter (NO extra criteria)
        # -------------------------------------
        timetables_filter = {
            "indicator": "custom-wyey07pb7",
            "status": "active",
            "merchantId": source_merchant_id
        }

        # -------------------------------------
        # Query timetables
        # -------------------------------------
        timetables_cursor = timetables_col.find(timetables_filter)
        timetables = await timetables_cursor.to_list(length=None)

        if not timetables:
            return {
                "message": "No timetables found for the source merchant.",
                "updated": 0
            }

        # -------------------------------------
        # Update timetables
        # -------------------------------------
        result = await timetables_col.update_many(
            timetables_filter,
            {
                "$addToSet": {
                    "sharedWithMerchants": {"$each": target_merchant_ids}
                }
            }
        )

        return {
            "message": "Timetables updated successfully.",
            "updated": result.modified_count,
            "sourceMerchantId": source_merchant_id,
            "targetMerchantIds": target_merchant_ids
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

@fastapi_app.post("/timetables/delete")
async def delete_timetables(payload: dict):
    """
    Remove shared merchant access from timetables.

    Steps:
    - Get source merchant by email → merchantId (optional)
    - Get target merchants by email → merchantIds
    - Fetch timetables where:
        indicator = "timetables"
        merchantId = source merchantId (if provided)
    - Remove target merchantIds from sharedWithMerchants
    """
    try:
        source_email = payload.get("sourceMerchantEmail")
        target_emails = payload.get("targetMerchantEmails", [])

        if not target_emails:
            return {"error": "Target merchant emails are required."}

        users_col = prop_db.users

        # -------------------------------------
        # Fetch source merchant (optional)
        # -------------------------------------
        source_merchant_id = None

        if source_email:
            source_merchant = await users_col.find_one({"email": source_email})

            if not source_merchant:
                return {"error": "Source merchant not found."}

            source_merchant_id = source_merchant.get("merchantId")
            if not source_merchant_id:
                return {"error": "Source merchant does not have merchantId."}

        # -------------------------------------
        # Fetch target merchants
        # -------------------------------------
        target_cursor = users_col.find({"email": {"$in": target_emails}})
        target_merchants = await target_cursor.to_list(length=None)

        if not target_merchants:
            return {"error": "No target merchants found for provided emails."}

        target_merchant_ids = [
            m.get("merchantId") for m in target_merchants if m.get("merchantId")
        ]

        if not target_merchant_ids:
            return {"error": "Target merchants do not have merchantId fields."}

        timetables_col = prop_db.formdatas

        # -------------------------------------
        # Build timetables filter (NO extra filters)
        # -------------------------------------
        timetables_filter = {
            "indicator": "custom-wyey07pb7",
            "status": "active"
        }

        if source_merchant_id:
            timetables_filter["merchantId"] = source_merchant_id

        # -------------------------------------
        # Query timetables
        # -------------------------------------
        timetables_cursor = timetables_col.find(timetables_filter)
        timetables = await timetables_cursor.to_list(length=None)

        if not timetables:
            return {
                "message": "No timetables matched the given criteria.",
                "updated": 0
            }

        # -------------------------------------
        # Remove merchant IDs
        # -------------------------------------
        result = await timetables_col.update_many(
            timetables_filter,
            {
                "$pull": {
                    "sharedWithMerchants": {"$in": target_merchant_ids}
                }
            }
        )

        return {
            "message": "Timetables updated successfully (deleted access).",
            "updated": result.modified_count,
            "sourceMerchantId": source_merchant_id,
            "targetMerchantIdsRemoved": target_merchant_ids
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}



@fastapi_app.get("/ledger-settings")
async def ledger_settings_list(ledgerType: str | None = Query(None)):
    await ensure_default_ledger_settings(db)
    try:
        settings = await list_ledger_settings(db, ledger_type=ledgerType)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"settings": settings}


@fastapi_app.get("/ledger-settings/{setting_id}")
async def ledger_settings_get(setting_id: str):
    await ensure_default_ledger_settings(db)
    try:
        setting = await get_ledger_setting(db, setting_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"setting": setting}


@fastapi_app.post("/ledger-settings")
async def ledger_settings_create(payload: dict = Body(...)):
    await ensure_default_ledger_settings(db)
    try:
        setting = await create_ledger_setting(db, payload)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"setting": setting}


@fastapi_app.put("/ledger-settings/{setting_id}")
async def ledger_settings_update(setting_id: str, payload: dict = Body(...)):
    try:
        setting = await update_ledger_setting(db, setting_id, payload)
    except ValueError as e:
        status = 404 if "not found" in str(e).lower() else 400
        raise HTTPException(status_code=status, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"setting": setting}


@fastapi_app.delete("/ledger-settings/{setting_id}")
async def ledger_settings_delete(setting_id: str):
    try:
        await delete_ledger_setting(db, setting_id)
    except ValueError as e:
        status = 404 if "not found" in str(e).lower() else 400
        raise HTTPException(status_code=status, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {"ok": True}


@fastapi_app.get("/cashflows/ledger")
async def get_cashflow_ledger(
    propertyId: str | None = Query(None),
    contactId: str | None = Query(None),
    activityPage: int = Query(1, ge=1),
    activityPageSize: int = Query(10, ge=1, le=100),
    ledgerType: str = Query(LEDGER_TYPE_OUR),
    settingId: str | None = Query(None),
):
    try:
        if propertyId and contactId:
            raise HTTPException(
                status_code=400,
                detail="Provide either propertyId or contactId, not both.",
            )
        if propertyId:
            group_type, group_id = GROUP_TYPE_PROPERTY, propertyId
        elif contactId:
            group_type, group_id = GROUP_TYPE_CONTACT, contactId
        else:
            raise HTTPException(
                status_code=400,
                detail="Either propertyId or contactId is required.",
            )

        ledger_type = normalize_ledger_type(ledgerType)
        setting = await resolve_ledger_setting(
            db, ledger_type=ledger_type, setting_id=settingId
        )
        ledger = await fetch_ledger_report(
            prop_db,
            group_type,
            group_id,
            activity_page=activityPage,
            activity_page_size=activityPageSize,
            ledger_type=ledger_type,
            setting=setting,
        )
        return ledger
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@fastapi_app.get("/cashflows/accrual-payment-matches")
async def get_accrual_payment_matches(
    accrualStartDate: str = Query(
        ..., description="Greece calendar start date for accruals YYYY-MM-DD"
    ),
    accrualEndDate: str = Query(
        ..., description="Greece calendar end date for accruals YYYY-MM-DD"
    ),
    paymentStartDate: str = Query(
        ..., description="Greece calendar start date for payments YYYY-MM-DD"
    ),
    paymentEndDate: str = Query(
        ..., description="Greece calendar end date for payments YYYY-MM-DD"
    ),
    page: int = Query(1, ge=1),
    pageSize: int = Query(20, ge=1, le=100),
):
    try:
        return await fetch_accrual_payment_matches(
            prop_db,
            accrualStartDate,
            accrualEndDate,
            paymentStartDate,
            paymentEndDate,
            page=page,
            page_size=pageSize,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@fastapi_app.get("/cashflows/ledger/export")
async def export_cashflow_ledger(
    propertyId: str | None = Query(None),
    contactId: str | None = Query(None),
    ledgerType: str = Query(LEDGER_TYPE_OUR),
    settingId: str | None = Query(None),
):
    try:
        if propertyId and contactId:
            raise HTTPException(
                status_code=400,
                detail="Provide either propertyId or contactId, not both.",
            )
        if propertyId:
            group_type, group_id = GROUP_TYPE_PROPERTY, propertyId
        elif contactId:
            group_type, group_id = GROUP_TYPE_CONTACT, contactId
        else:
            raise HTTPException(
                status_code=400,
                detail="Either propertyId or contactId is required.",
            )

        ledger_type = normalize_ledger_type(ledgerType)
        setting = await resolve_ledger_setting(
            db, ledger_type=ledger_type, setting_id=settingId
        )
        ledger = await fetch_ledger_report(
            prop_db,
            group_type,
            group_id,
            include_all_activities=True,
            ledger_type=ledger_type,
            setting=setting,
        )
        excel_bytes = build_ledger_excel(ledger)
        filename = f"{ledger_type}-ledger-report-{group_type}-{group_id}.xlsx"
        return StreamingResponse(
            io.BytesIO(excel_bytes),
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

CASHFLOW_FIELD_TO_BE_SHARED = "field-1781250886138-4wcuu70z7"


def _build_cashflow_share_filter(filters: dict, source_merchant_id: str | None = None) -> dict:
    """
    Build a Mongo filter for cashflows share/unshare.

    Empty / unset filters have no effect. Selected filters are AND-combined.
    """
    cashflows_filter: dict = {
        "indicator": "custom-a462rgbzo",
        "status": "active",
    }
    if source_merchant_id:
        cashflows_filter["merchantId"] = source_merchant_id

    and_conditions: list[dict] = []

    yes_no_fields = {
        "toBeShared": CASHFLOW_FIELD_TO_BE_SHARED,
    }
    for key, field_id in yes_no_fields.items():
        value = filters.get(key)
        if isinstance(value, str) and value.strip() in ("Yes", "No"):
            and_conditions.append({f"data.{field_id}": value.strip()})

    if and_conditions:
        cashflows_filter["$and"] = and_conditions

    return cashflows_filter


@fastapi_app.post("/cashflows/add")
async def add_cashflows(payload: dict):
    """
    Add shared merchant access to cashflows.

    Steps:
    - Get source merchant by email → merchantId
    - Get target merchants by email → merchantIds
    - Filter cashflows by indicator, status, merchantId, and optional field filters
    - Add target merchantIds to sharedWithMerchants
    """
    try:
        source_email = payload.get("sourceMerchantEmail")
        target_emails = payload.get("targetMerchantEmails", [])
        filters = payload.get("filters", {}) or {}

        if not source_email or not target_emails:
            return {
                "error": "Source merchant email and target merchant emails are required."
            }

        users_col = prop_db.users

        # -------------------------------------
        # Fetch source merchant
        # -------------------------------------
        source_merchant = await users_col.find_one({"email": source_email})

        if not source_merchant:
            return {"error": "Source merchant not found."}

        source_merchant_id = source_merchant.get("merchantId")
        if not source_merchant_id:
            return {"error": "Source merchant does not have merchantId."}

        # -------------------------------------
        # Fetch target merchants
        # -------------------------------------
        target_cursor = users_col.find({"email": {"$in": target_emails}})
        target_merchants = await target_cursor.to_list(length=None)

        if not target_merchants:
            return {"error": "No target merchants found for provided emails."}

        target_merchant_ids = [
            m.get("merchantId") for m in target_merchants if m.get("merchantId")
        ]

        if not target_merchant_ids:
            return {"error": "Target merchants do not have merchantId fields."}

        cashflows_col = prop_db.formdatas

        # -------------------------------------
        # Build cashflows filter
        # -------------------------------------
        cashflows_filter = _build_cashflow_share_filter(filters, source_merchant_id)

        # -------------------------------------
        # Query cashflows
        # -------------------------------------
        cashflows_cursor = cashflows_col.find(cashflows_filter)
        cashflows = await cashflows_cursor.to_list(length=None)

        if not cashflows:
            return {
                "message": "No cashflows matched the given filters.",
                "updated": 0
            }

        # -------------------------------------
        # Update cashflows
        # -------------------------------------
        result = await cashflows_col.update_many(
            cashflows_filter,
            {
                "$addToSet": {
                    "sharedWithMerchants": {"$each": target_merchant_ids}
                }
            }
        )

        return {
            "message": "Cashflows updated successfully.",
            "updated": result.modified_count,
            "sourceMerchantId": source_merchant_id,
            "targetMerchantIds": target_merchant_ids,
            "filtersApplied": cashflows_filter,
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

@fastapi_app.post("/cashflows/delete")
async def delete_cashflows(payload: dict):
    """
    Remove shared merchant access from cashflows.

    Steps:
    - Get source merchant by email → merchantId (optional)
    - Get target merchants by email → merchantIds
    - Filter cashflows by indicator, status, optional merchantId, and optional field filters
    - Remove target merchantIds from sharedWithMerchants
    """
    try:
        source_email = payload.get("sourceMerchantEmail")
        target_emails = payload.get("targetMerchantEmails", [])
        filters = payload.get("filters", {}) or {}

        if not target_emails:
            return {"error": "Target merchant emails are required."}

        users_col = prop_db.users

        # -------------------------------------
        # Fetch source merchant (optional)
        # -------------------------------------
        source_merchant_id = None

        if source_email:
            source_merchant = await users_col.find_one({"email": source_email})

            if not source_merchant:
                return {"error": "Source merchant not found."}

            source_merchant_id = source_merchant.get("merchantId")
            if not source_merchant_id:
                return {"error": "Source merchant does not have merchantId."}

        # -------------------------------------
        # Fetch target merchants
        # -------------------------------------
        target_cursor = users_col.find({"email": {"$in": target_emails}})
        target_merchants = await target_cursor.to_list(length=None)

        if not target_merchants:
            return {"error": "No target merchants found for provided emails."}

        target_merchant_ids = [
            m.get("merchantId") for m in target_merchants if m.get("merchantId")
        ]

        if not target_merchant_ids:
            return {"error": "Target merchants do not have merchantId fields."}

        cashflows_col = prop_db.formdatas

        # -------------------------------------
        # Build cashflows filter
        # -------------------------------------
        cashflows_filter = _build_cashflow_share_filter(filters, source_merchant_id)

        # -------------------------------------
        # Query cashflows
        # -------------------------------------
        cashflows_cursor = cashflows_col.find(cashflows_filter)
        cashflows = await cashflows_cursor.to_list(length=None)

        if not cashflows:
            return {
                "message": "No cashflows matched the given filters.",
                "updated": 0
            }

        # -------------------------------------
        # Remove merchant IDs
        # -------------------------------------
        result = await cashflows_col.update_many(
            cashflows_filter,
            {
                "$pull": {
                    "sharedWithMerchants": {"$in": target_merchant_ids}
                }
            }
        )

        return {
            "message": "Cashflows updated successfully (deleted access).",
            "updated": result.modified_count,
            "sourceMerchantId": source_merchant_id,
            "targetMerchantIdsRemoved": target_merchant_ids,
            "filtersApplied": cashflows_filter,
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

async def process_activity_summary_job(job_id: str, start_date: str, end_date: str, client_ids: list[str] | None = None):
    try:
        forms_col = prop_db.formdatas
        summary_col = db.property_activity_summary
        jobs_col = db.activity_summary_jobs

        # Convert dates to datetime
        start_date = datetime.fromisoformat(start_date)
        end_date = datetime.fromisoformat(end_date)

        # Aggregation pipeline
        pipeline: list[dict[str, Any]] = [
            {
                "$match": {
                    "indicator": "custom-wyey07pb7",
                    "metadata.createdAt": {
                        "$gte": start_date,
                        "$lte": end_date
                    }
                }
            },
            {
                "$project": {
                    "indicator": 1,
                    "activityDescription": "$data.field-1760213212062-ask5v2fuy",
                    "pairs": [
                        {"client": "$data.field-1760213170764-fhjgcg5u0",
                         "property": "$data.field-1760213192233-byk1fbajy"},
                        {"client": "$data.field-1762112354057-0rwwvsbo0",
                         "property": "$data.field-1762112936496-lcg46gwiy"},
                        {"client": "$data.field-1762112414711-wp3hdmt1n",
                         "property": "$data.field-1762112987608-45lv27qbc"},
                        {"client": "$data.field-1764147273289-bqudbub97",
                         "property": "$data.field-1764147281268-oqtfditkd"},
                        {"client": "$data.field-1764147276663-da6q4ymmr",
                         "property": "$data.field-1764147283488-svx61v7j3"},
                        {"client": "$data.field-1764147278883-5oxys6rmc",
                         "property": "$data.field-1764147285842-qbxk0iz1e"},
                    ]
                }
            },
            {"$unwind": "$pairs"},
            {
                "$match": {
                    "pairs.client": {"$ne": None},
                    "pairs.property": {"$ne": None}
                }
            }
        ]

        if client_ids:
            client_ids = [str(cid) for cid in client_ids]
            regex = "|".join([f"\\|{cid}$" for cid in client_ids])

            pipeline.append(
                {
                    "$match": {
                        "pairs.client": {
                            "$regex": regex
                        }
                    }
                }
            )

        pipeline.append(
            {
                "$group": {
                    "_id": {
                        "client": "$pairs.client",
                        "property": "$pairs.property"
                    },
                    "indicator": {"$first": "$indicator"},
                    "activities": {"$push": "$activityDescription"}
                }
            }
        )

        cursor = forms_col.aggregate(pipeline)
        results = await cursor.to_list(length=None)

        await jobs_col.update_one({"_id": job_id}, {"$set": {"total": len(results)}})

        for res in results:
            client = res["_id"]["client"]
            property_ = res["_id"]["property"]
            activities = res.get("activities", [])
            indicator = res.get("indicator", "custom-wyey07pb7")

            existing_doc = await summary_col.find_one(
                {"clientId": client, "propertyId": property_, "indicator": indicator},
                {"status": 1}
            )
            if existing_doc and existing_doc.get("status") == "ready to send":
                await jobs_col.update_one({"_id": job_id}, {"$inc": {"processed": 1}})
                continue

            activities_text = "\n".join([str(a) for a in activities if a])
            prompt = f"""
            You are an assistant writing a professional email to a property owner.

            The purpose of this email is to clearly summarize activities performed for their property.

            EMAIL STRUCTURE (MUST FOLLOW EXACTLY):

            1) Opening greeting:
               Start with:
               "Sayın Mülk Sahibi,"

            2) Introduction line (one sentence only):
               Write a short introductory sentence explaining that the email contains a summary of activities performed for the property.

            3) Activity summary:
               - Present the activities as BULLET POINTS.
               - Each bullet should summarize one activity.
               - Do NOT modify names, places, or dates.
               - Translate all activity descriptions into Turkish.
               - Do NOT add assumptions.

            4) Closing:
               End the email with:
               "İlginiz için teşekkür ederim."
               Followed by:
               "Saygılarımla,
               Kostas"

            STRICT RULES:
            - Do NOT include a subject line.
            - Write ONLY the email body.
            - Whole resultant email body should only be in Turkish (including activities and greetings).
            - Describe activities as reported events, not actions personally performed.

            Email structure MUST be:

            Greeting

            Intro sentence

            • Activity 1  
            • Activity 2  

            Closing  
            Signature

            Activities:
            {activities_text}
            """

            summary_text = generate_text_with_model(prompt)

            # Fetch client email
            client_email = None
            try:
                if "|" in client:
                    pid = client.split("|")[-1].strip()
                    pid_float = float(pid)
                    contact_doc = await forms_col.find_one({"pid": pid_float})
                    client_email = contact_doc.get("data", {}).get("field-1741774690043-v7jylsjj2")
            except:
                client_email = None

            # Upsert summary
            await summary_col.update_one(
                {"clientId": client, "propertyId": property_, "indicator": indicator},
                {"$set": {
                    "activities": activities,
                    "summary": summary_text,
                    "clientEmail": client_email,
                    "status": "pending",
                    "periodStart": start_date,
                    "periodEnd": end_date,
                    "createdAt": datetime.utcnow(),
                    "updatedAt": datetime.utcnow()
                }},
                upsert=True
            )

            # Increment processed count
            await jobs_col.update_one({"_id": job_id}, {"$inc": {"processed": 1}})

        # Mark job completed
        await jobs_col.update_one(
            {"_id": job_id},
            {"$set": {"status": "completed", "finishedAt": datetime.utcnow()}}
        )

    except Exception as e:
        print("Background job error:", e)
        await jobs_col.update_one(
            {"_id": job_id},
            {"$set": {"status": "failed", "error": str(e)}}
        )


@fastapi_app.post("/forms/group-by-client-property")
async def group_forms_by_client_property(payload: dict, background_tasks: BackgroundTasks):
    """
    Start a background job for generating property activity summaries.
    Returns immediately with jobId.
    """
    try:
        start_date = payload.get("startDate")
        end_date = payload.get("endDate")
        client_ids = payload.get("clientIds")

        if not start_date or not end_date:
            return {"error": "startDate and endDate are required"}

        jobs_col = db.activity_summary_jobs

        # Insert job doc with status running
        job_id = str(uuid.uuid4())
        await jobs_col.insert_one({
            "_id": job_id,
            "total": 0,
            "processed": 0,
            "status": "running",
            "startedAt": datetime.utcnow(),
            "finishedAt": None
        })

        # Add background task
        background_tasks.add_task(process_activity_summary_job, job_id, start_date, end_date, client_ids)

        return {"jobId": job_id}

    except Exception as e:
        return {"error": str(e)}

@fastapi_app.get("/forms/activity-summary-progress/{job_id}")
async def get_activity_summary_progress(job_id: str):
    try:
        progress_doc = await db.activity_summary_jobs.find_one({"_id": job_id})
        if not progress_doc:
            return {"error": "Job not found"}
        return progress_doc
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

def _serialize_summary_doc(doc: dict) -> dict:
    doc["_id"] = str(doc["_id"])
    for key in ("createdAt", "updatedAt", "periodStart", "periodEnd", "scheduledSendAt", "emailSentAt"):
        value = doc.get(key)
        if value is not None and hasattr(value, "isoformat"):
            doc[key] = value.isoformat() + "Z"
        elif value is not None and isinstance(value, str) and key == "scheduledSendAt" and not value.endswith("Z"):
            doc[key] = value + "Z" if "T" in value else value
    return doc


@fastapi_app.get("/property-activity-summaries")
async def get_property_activity_summaries():
    try:
        summary_col = db.property_activity_summary
        cursor = summary_col.find({}).sort("createdAt", -1).limit(50)  # latest 50
        results = await cursor.to_list(length=None)

        for doc in results:
            if doc.get("status") == "ready to send":
                scheduled = get_next_hourly_run_greece()
                doc["scheduledSendAt"] = scheduled
                await summary_col.update_one(
                    {"_id": doc["_id"]},
                    {"$set": {"scheduledSendAt": scheduled, "updatedAt": datetime.utcnow()}},
                )
            _serialize_summary_doc(doc)

        return {
            "count": len(results),
            "data": results
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

@fastapi_app.patch("/activity-summary/{summary_id}/status")
async def update_activity_summary_status(summary_id: str, payload: dict):
    new_status = payload.get("status")
    if new_status not in ("pending", "ready to send"):
        return {"error": "status must be 'pending' or 'ready to send'"}

    summary_col = db.property_activity_summary
    existing = await summary_col.find_one({"_id": ObjectId(summary_id)})
    if not existing:
        return {"error": "Summary not found"}

    current_status = existing.get("status")
    if new_status == "pending" and current_status != "ready to send":
        return {"error": "Only 'ready to send' summaries can be reverted to pending"}
    if new_status == "ready to send" and current_status != "pending":
        return {"error": "Only 'pending' summaries can be marked ready to send"}

    update_fields: dict = {"status": new_status, "updatedAt": datetime.utcnow()}
    if new_status == "ready to send":
        update_fields["scheduledSendAt"] = get_next_hourly_run_greece()
    else:
        update_fields["scheduledSendAt"] = None

    await summary_col.update_one(
        {"_id": ObjectId(summary_id)},
        {"$set": update_fields}
    )
    scheduled = update_fields.get("scheduledSendAt")
    return {
        "success": True,
        "scheduledSendAt": (scheduled.isoformat() + "Z") if scheduled else None,
    }

@fastapi_app.post("/jobs/daily-activity")
async def control_daily_activity_job(action: str):
    if action not in ["start", "stop"]:
        return {"error": "action must be start or stop"}

    doc = await db.job_control.find_one({"_id": "daily_activity_email_job"})
    running = doc.get("running") if doc else False

    if action == "start":
        if running:
            return {"message": "Job already running"}

        # set status to start
        await db.job_control.update_one(
            {"_id": "daily_activity_email_job"},
            {"$set": {"status": "start"}},
            upsert=True
        )

        # start job if not already running
        if not running:
            asyncio.create_task(send_daily_activity_emails(prop_db, db))

        return {"message": "Job started"}

    if action == "stop":
        # set status to stop
        await db.job_control.update_one(
            {"_id": "daily_activity_email_job"},
            {"$set": {"status": "stop"}},
            upsert=True
        )
        return {"message": "Stop signal sent"}


@fastapi_app.post("/jobs/incomplete-timetables-email")
async def control_incomplete_timetables_email_job(action: str):
    if action not in ["start", "stop"]:
        return {"error": "action must be start or stop"}

    job_id = "incomplete_timetables_email_job"
    doc = await db.job_control.find_one({"_id": job_id})
    running = doc.get("running") if doc else False

    if action == "start":
        if running:
            return {"message": "Job already running"}

        await db.job_control.update_one(
            {"_id": job_id},
            {"$set": {"status": "start"}},
            upsert=True,
        )
        asyncio.create_task(send_incomplete_timetables_daily_email(prop_db, db))
        return {"message": "Job started"}

    await db.job_control.update_one(
        {"_id": job_id},
        {"$set": {"status": "stop"}},
        upsert=True,
    )
    return {"message": "Stop signal sent"}


@fastapi_app.post("/jobs/incomplete-cashflows-email")
async def control_incomplete_cashflows_email_job(action: str):
    if action not in ["start", "stop"]:
        return {"error": "action must be start or stop"}

    job_id = "incomplete_cashflows_email_job"
    doc = await db.job_control.find_one({"_id": job_id})
    running = doc.get("running") if doc else False

    if action == "start":
        if running:
            return {"message": "Job already running"}

        await db.job_control.update_one(
            {"_id": job_id},
            {"$set": {"status": "start"}},
            upsert=True,
        )
        asyncio.create_task(send_incomplete_cashflows_daily_email(prop_db, db))
        return {"message": "Job started"}

    await db.job_control.update_one(
        {"_id": job_id},
        {"$set": {"status": "stop"}},
        upsert=True,
    )
    return {"message": "Stop signal sent"}


@fastapi_app.post("/jobs/operator-activity-email")
async def control_operator_activity_email_job(action: str):
    if action not in ["start", "stop"]:
        return {"error": "action must be start or stop"}

    job_id = "operator_activity_email_job"
    doc = await db.job_control.find_one({"_id": job_id})
    running = doc.get("running") if doc else False

    if action == "start":
        if running:
            return {"message": "Job already running"}

        await db.job_control.update_one(
            {"_id": job_id},
            {"$set": {"status": "start"}},
            upsert=True,
        )
        asyncio.create_task(send_operator_activity_daily_email(prop_db, db))
        return {"message": "Job started"}

    await db.job_control.update_one(
        {"_id": job_id},
        {"$set": {"status": "stop"}},
        upsert=True,
    )
    return {"message": "Stop signal sent"}


@fastapi_app.post("/jobs/sync-cashflow-refs")
async def control_sync_cashflow_refs_job(action: str):
    if action not in ["start", "stop"]:
        return {"error": "action must be start or stop"}

    job_id = "sync_cashflow_refs_job"
    doc = await db.job_control.find_one({"_id": job_id})
    running = doc.get("running") if doc else False

    if action == "start":
        if running:
            return {"message": "Job already running"}

        await db.job_control.update_one(
            {"_id": job_id},
            {"$set": {"status": "start"}},
            upsert=True,
        )
        asyncio.create_task(run_sync_cashflow_refs_job(prop_db, db))
        return {"message": "Job started"}

    await db.job_control.update_one(
        {"_id": job_id},
        {"$set": {"status": "stop"}},
        upsert=True,
    )
    return {"message": "Stop signal sent"}


@fastapi_app.get("/jobs/sync-cashflow-refs")
async def get_sync_cashflow_refs_job_status():
    job_id = "sync_cashflow_refs_job"
    doc = await db.job_control.find_one({"_id": job_id}) or {}
    finished_at = doc.get("finishedAt")
    started_at = doc.get("startedAt")
    return {
        "running": bool(doc.get("running")),
        "status": doc.get("status"),
        "lastResult": doc.get("lastResult"),
        "lastError": doc.get("lastError"),
        "startedAt": started_at.isoformat() + "Z" if started_at else None,
        "finishedAt": finished_at.isoformat() + "Z" if finished_at else None,
    }


@fastapi_app.post("/jobs/sync-timetable-refs")
async def control_sync_timetable_refs_job(action: str):
    if action not in ["start", "stop"]:
        return {"error": "action must be start or stop"}

    job_id = "sync_timetable_refs_job"
    doc = await db.job_control.find_one({"_id": job_id})
    running = doc.get("running") if doc else False

    if action == "start":
        if running:
            return {"message": "Job already running"}

        await db.job_control.update_one(
            {"_id": job_id},
            {"$set": {"status": "start"}},
            upsert=True,
        )
        asyncio.create_task(run_sync_timetable_refs_job(prop_db, db))
        return {"message": "Job started"}

    await db.job_control.update_one(
        {"_id": job_id},
        {"$set": {"status": "stop"}},
        upsert=True,
    )
    return {"message": "Stop signal sent"}


@fastapi_app.post("/jobs/recurrent-accruals")
async def control_recurrent_accrual_job(action: str):
    if action not in ["start", "stop"]:
        return {"error": "action must be start or stop"}

    job_id = "recurrent_accrual_job"
    doc = await db.job_control.find_one({"_id": job_id})
    running = doc.get("running") if doc else False

    if action == "start":
        if running:
            return {"message": "Job already running"}

        await db.job_control.update_one(
            {"_id": job_id},
            {"$set": {"status": "start"}},
            upsert=True,
        )
        asyncio.create_task(run_recurrent_accrual_job(prop_db, db))
        return {"message": "Job started"}

    await db.job_control.update_one(
        {"_id": job_id},
        {"$set": {"status": "stop"}},
        upsert=True,
    )
    return {"message": "Stop signal sent"}


@fastapi_app.get("/jobs/recurrent-accruals")
async def get_recurrent_accrual_job_status():
    job_id = "recurrent_accrual_job"
    doc = await db.job_control.find_one({"_id": job_id}) or {}
    finished_at = doc.get("finishedAt")
    started_at = doc.get("startedAt")
    return {
        "running": bool(doc.get("running")),
        "status": doc.get("status"),
        "lastResult": doc.get("lastResult"),
        "lastError": doc.get("lastError"),
        "startedAt": started_at.isoformat() + "Z" if started_at else None,
        "finishedAt": finished_at.isoformat() + "Z" if finished_at else None,
    }


@fastapi_app.get("/jobs/sync-timetable-refs")
async def get_sync_timetable_refs_job_status():
    job_id = "sync_timetable_refs_job"
    doc = await db.job_control.find_one({"_id": job_id}) or {}
    finished_at = doc.get("finishedAt")
    started_at = doc.get("startedAt")
    return {
        "running": bool(doc.get("running")),
        "status": doc.get("status"),
        "lastResult": doc.get("lastResult"),
        "lastError": doc.get("lastError"),
        "startedAt": started_at.isoformat() + "Z" if started_at else None,
        "finishedAt": finished_at.isoformat() + "Z" if finished_at else None,
    }


@fastapi_app.post("/contacts/merge")
async def merge_contacts(payload: dict):
    """
    Merge selected safe fields from source contact into target contact using `pid`.

    Rules:
    - Only copy whitelisted fields
    - Support string and numeric values
    - Skip dropdown/list/object fields
    - Always wrap copied value in [[copied value]]
    - Append if target already has value
    - Create field if it doesn't exist
    - Prevent duplicate copies
    """

    try:
        source_pid = payload.get("sourcePid")
        target_pid = payload.get("targetPid")

        if not source_pid or not target_pid:
            return {"error": "sourcePid and targetPid are required"}

        # -------------------------------------
        # Convert PIDs to float for exact match
        # -------------------------------------
        try:
            source_pid = float(source_pid)
            target_pid = float(target_pid)
        except (TypeError, ValueError):
            return {"error": "sourcePid and targetPid must be numeric"}

        contacts_col = prop_db.formdatas

        # -------------------------------------
        # Whitelisted fields only
        # -------------------------------------
        ALLOWED_FIELDS = [
            "field-1741774547654-ngd30kdcz",
            "field-1741774690043-v7jylsjj2",
            "field-1741774642959-g8l3j9yme",
            "field-1751377453325-eif6cg1yp",
            "field-1741778098761-w10f6zg6y",
            "field-1745914503153-73tyam06q",
            "field-1751377709092-a44a6m9px",
            "field-1751377734726-f0hlm1tkr",
            "field-1760945872507-tomtkn6yb",
            "field-1768399734695-hz3nq7elt",
            "field-1745915499881-67etnrprz",
            "field-1762246758924-y1cx4g60z",
            "field-1762246766511-7vinotanl",
            "field-1762246773109-0r5kzsu3d",
            "field-1741778662831-kkrtmk0rq",
            "field-1741778693472-wpdiqsbbm",
            "field-1755756234023-phau9a42d",
            "field-1741778757278-vf6d9ep1y",
            "field-1741778789938-qll8v614c",
        ]
        NAME_FIELD = "field-1741774547654-ngd30kdcz"

        # -------------------------------------
        # Fetch source and target contacts
        # -------------------------------------
        source_contact = await contacts_col.find_one({"pid": source_pid})
        target_contact = await contacts_col.find_one({"pid": target_pid})

        if not source_contact:
            return {"error": "Source contact not found"}

        if not target_contact:
            return {"error": "Target contact not found"}

        source_data = source_contact.get("data", {})
        target_data = target_contact.get("data", {})
        target_name = str(target_data.get(NAME_FIELD))

        updated_fields = []

        # -------------------------------------
        # Merge logic
        # -------------------------------------
        for field in ALLOWED_FIELDS:
            source_value = source_data.get(field)

            if source_value is None:
                continue

            # Allow string or any numeric type
            if not isinstance(source_value, (str, numbers.Number)):
                continue

            source_value = str(source_value)

            target_value = target_data.get(field, None)

            # Field does not exist OR empty → create with [[value]]
            if target_value is None or target_value == "":
                target_data[field] = f"[[{source_value}]]"
                updated_fields.append(field)
                continue

            target_value = str(target_value)

            # Prevent duplicate copy
            if f"[[{source_value}]]" in target_value:
                continue

            # Append copied value
            target_data[field] = f"{target_value} [[{source_value}]]"
            updated_fields.append(field)

        # -------------------------------------
        # Update target contact in MongoDB
        # -------------------------------------
        result = await contacts_col.update_one(
            {"pid": target_pid},
            {
                "$set": {
                    "data": target_data,
                    "metadata.updatedAt": datetime.utcnow()
                }
            }
        )

        if result.modified_count > 0:
            name_field = "field-1741774547654-ngd30kdcz"
            source_name_value = source_data.get(name_field)
            if source_name_value and not str(source_name_value).startswith("[[OLD]]"):
                source_data[name_field] = f"[[OLD]] {source_name_value}"
                await contacts_col.update_one(
                    {"pid": source_pid},
                    {"$set": {"data": source_data, "metadata.updatedAt": datetime.utcnow()}}
                )

            # ---------------------------------
            # Update activities
            # ---------------------------------
            ACTIVITY_FIELDS = [
                "field-1760213170764-fhjgcg5u0",
                "field-1762112354057-0rwwvsbo0",
                "field-1762112414711-wp3hdmt1n",
                "field-1764147273289-bqudbub97",
                "field-1764147276663-da6q4ymmr",
                "field-1764147278883-5oxys6rmc",
            ]
            source_pid_int = int(source_pid)
            target_pid_int = int(target_pid)

            query = {
                "indicator": "custom-wyey07pb7",
                "$or": [
                    {f"data.{field}": {"$regex": f"\\|{source_pid_int}$"}}
                    for field in ACTIVITY_FIELDS
                ]
            }

            activities = contacts_col.find(query)

            async for activity in activities:

                activity_data = activity.get("data", {})

                # Skip if target already exists
                already_exists = any(
                    str(activity_data.get(field, "")).endswith(f"|{target_pid_int}")
                    for field in ACTIVITY_FIELDS
                )

                if already_exists:
                    continue

                # Find empty field
                empty_field = None

                for field in ACTIVITY_FIELDS:
                    if not activity_data.get(field):
                        empty_field = field
                        break

                if not empty_field:
                    continue

                # Insert target activity
                activity_data[empty_field] = f"{target_name}|{target_pid_int}"

                await contacts_col.update_one(
                    {"_id": activity["_id"]},
                    {
                        "$set": {
                            "data": activity_data,
                            "metadata.updatedAt": datetime.utcnow()
                        }
                    }
                )

            comments_col = prop_db.comments
            await comments_col.update_many(
                {"formId": str(source_contact["_id"])},
                {
                    "$set": {
                        "formId": str(target_contact["_id"]),
                        "metadata.updatedAt": datetime.utcnow()
                    }
                }
            )

        return {
            "message": "Contacts merged successfully",
            "sourcePid": source_pid,
            "targetPid": target_pid,
            "modifiedCount": result.modified_count,
            "updatedFieldsCount": len(updated_fields),
            "updatedFields": updated_fields
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@fastapi_app.post("/job-control/expiry/email-recipients")
async def upsert_job_control(payload: dict = Body(...)):
    job_id = payload.get("job_id")
    emails_str = payload.get("emails")

    if not job_id or not emails_str:
        return {"success": False, "message": "job_id and emails are required"}

    # Convert comma-separated string to list and clean spaces
    email_list = [email.strip() for email in emails_str.split(",") if email.strip()]

    await db.job_control.update_one(
        {"_id": job_id},
        {
            "$set": {
                "recipients": email_list,
                "updatedAt": datetime.utcnow()
            }
        },
        upsert=True
    )

    return {"success": True}

@fastapi_app.get("/job-control/expiry")
async def get_expiry_job_controls():
    # Only include expiry jobs
    expiry_job_ids = ["ide_expiry_job", "lease_expiry_job", "passport_expiry_job"]
    cursor = db.job_control.find({"_id": {"$in": expiry_job_ids}})

    jobs = []

    async for doc in cursor:
        jobs.append({
            "job_id": doc.get("_id"),
            "recipients": doc.get("recipients", [])
        })

    return {
        "success": True,
        "data": jobs
    }

EMAIL_RECIPIENT_JOB_IDS = [
    "common_expenses_owner_email_job",
    "electricity_bill_owner_email_job",
    "water_bill_owner_email_job",
]


def _parse_email_list(emails_str) -> list[str]:
    if emails_str is None:
        return []
    if not isinstance(emails_str, str):
        emails_str = str(emails_str)
    return [email.strip() for email in emails_str.split(",") if email.strip()]


@fastapi_app.get("/job-control/email-recipients")
async def get_job_email_recipients():
    cursor = db.job_control.find({"_id": {"$in": EMAIL_RECIPIENT_JOB_IDS}})
    by_id = {}
    async for doc in cursor:
        by_id[doc.get("_id")] = {
            "job_id": doc.get("_id"),
            "to": doc.get("to", []) or [],
            "cc": doc.get("cc", []) or [],
        }

    jobs = [
        by_id.get(job_id, {"job_id": job_id, "to": [], "cc": []})
        for job_id in EMAIL_RECIPIENT_JOB_IDS
    ]
    return {"success": True, "data": jobs}


@fastapi_app.post("/job-control/email-recipients")
async def upsert_job_email_recipients(payload: dict = Body(...)):
    job_id = payload.get("job_id")
    if not job_id:
        return {"success": False, "message": "job_id is required"}
    if job_id not in EMAIL_RECIPIENT_JOB_IDS:
        return {"success": False, "message": f"Unsupported job_id: {job_id}"}

    to_list = _parse_email_list(payload.get("to", ""))
    cc_list = _parse_email_list(payload.get("cc", ""))

    await db.job_control.update_one(
        {"_id": job_id},
        {
            "$set": {
                "to": to_list,
                "cc": cc_list,
                "updatedAt": datetime.utcnow(),
            }
        },
        upsert=True,
    )
    return {"success": True}


@fastapi_app.post("/crawler/spitogatos")
async def trigger_spitogatos_crawl(payload: dict):
    try:
        url = payload.get("url")
        pages = payload.get("pages", 3)
        cookie = payload.get("cookie")
        prop_token = payload.get("prop-token") or PROP_AUTH_TOKEN

        if not url or not pages or not cookie or not prop_token:
            raise HTTPException(
                status_code=400,
                detail="url, pages, cookie and prop token are required"
            )

        crawler = SpitogatosCrawler(prop_db.formdatas, db, cookie, prop_token)

        result = await crawler.crawl(
            base_url=url,
            total_pages=pages
        )

        return {
            "status": "completed",
            "total": result
        }

    except AuthExpiredError as e:
        raise HTTPException(
            status_code=401,
            detail=str(e)
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@fastapi_app.post("/crawler/spitogatos/stop")
async def stop_crawler():
    await db.job_control.update_one(
        {"_id": "spitogatos_crawler_job"},
        {"$set": {"status": "stop"}}
    )
    return {"status": "stopping"}

@fastapi_app.post("/property-filters/add")
async def add_property_filter(payload: dict):
    try:
        email = payload.get("email")
        source = payload.get("source")
        purpose = payload.get("purpose")
        category = payload.get("category")
        area = payload.get("area")

        price = payload.get("price", {})
        surface = payload.get("surface", {})

        if not email:
            return {"error": "Email is required."}

        # -------------------------------------
        # Normalize ranges
        # -------------------------------------
        def to_number(value):
            try:
                return float(value)
            except:
                return None

        price_min = to_number(price.get("min"))
        price_max = to_number(price.get("max"))

        surface_min = to_number(surface.get("min"))
        surface_max = to_number(surface.get("max"))

        filters_col = prop_db.propertyfilters

        # -------------------------------------
        # Fetch existing
        # -------------------------------------
        existing = await filters_col.find_one({"clientEmail": email})

        created_at = (
            existing.get("createdAt")
            if existing and existing.get("createdAt")
            else datetime.utcnow()
        )

        # -------------------------------------
        # Build comparable doc (NO timestamps)
        # -------------------------------------
        new_doc = {
            "clientEmail": email,
            "source": source
        }

        if purpose:
            new_doc["purpose"] = purpose

        if category:
            new_doc["category"] = category

        if area:
            new_doc["area"] = area

        # price
        if price_min is not None or price_max is not None:
            new_doc["price"] = {}
            if price_min is not None:
                new_doc["price"]["min"] = price_min
            if price_max is not None:
                new_doc["price"]["max"] = price_max

        # surface
        if surface_min is not None or surface_max is not None:
            new_doc["surface"] = {}
            if surface_min is not None:
                new_doc["surface"]["min"] = surface_min
            if surface_max is not None:
                new_doc["surface"]["max"] = surface_max

        # -------------------------------------
        # Skip if no changes
        # -------------------------------------
        if not has_changes(existing, new_doc):
            return {
                "message": "No changes detected.",
                "skipped": True
            }

        # -------------------------------------
        # Final doc with timestamps
        # -------------------------------------
        doc = {
            **new_doc,
            "createdAt": created_at,
            "updatedAt": datetime.utcnow()
        }

        # -------------------------------------
        # REPLACE
        # -------------------------------------
        result = await filters_col.replace_one(
            {"clientEmail": email},
            doc,
            upsert=True
        )

        return {
            "message": "Property filter saved successfully.",
            "upserted": result.upserted_id is not None,
            "replaced": result.modified_count > 0
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

@fastapi_app.get("/property-filters/{email}")
async def get_property_filter(email: str):
    try:
        if not email:
            return {"error": "Email is required."}

        filters_col = prop_db.propertyfilters

        doc = await filters_col.find_one({"clientEmail": email})

        if not doc:
            return {"message": "No filter found for this email."}

        return json.loads(json_util.dumps(doc))

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}

@fastapi_app.patch("/jobs/share-property")
async def control_share_property_job(payload: dict):
    try:
        status = payload.get("status")

        if status not in ["enable", "disable"]:
            return {"error": "Invalid status. Use 'enable' or 'disable'."}

        await db.job_control.update_one(
            {"_id": "share_property_job"},
            {"$set": {"status": status}},
            upsert=True
        )

        if status == "enable":
            return {"message": "Share property job enabled."}
        else:
            return {"message": "Share property job disabled."}

    except Exception as e:
        return {"error": str(e)}

@fastapi_app.get("/jobs/share-property")
async def get_share_property_job_status():
    control = await db.job_control.find_one(
        {"_id": "share_property_job"}
    )

    return {
        "status": control.get("status") if control else "disable"
    }

@fastapi_app.get("/property-filters")
async def get_all_property_filters(
    page: int = Query(1, ge=1),
    page_size: int = Query(5, ge=1, le=100)
):
    try:
        filters_col = prop_db.propertyfilters

        skip = (page - 1) * page_size

        cursor = (
            filters_col.find({})
            .sort("_id", -1)
            .skip(skip)
            .limit(page_size)
        )

        results = []

        async for doc in cursor:
            # ✅ FIX: serialize each document properly
            results.append(json.loads(json_util.dumps(doc)))

        total = await filters_col.count_documents({})

        return {
            "page": page,
            "page_size": page_size,
            "total": total,
            "data": results
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

@fastapi_app.delete("/property-filters/{email}")
async def delete_property_filter(email: str):
    try:
        if not email:
            return {"error": "Email is required."}

        filters_col = prop_db.propertyfilters

        result = await filters_col.delete_one({"clientEmail": email})

        if result.deleted_count == 0:
            return {"message": "No filter found for this email."}

        return {
            "message": "Property filter deleted successfully.",
            "deleted": True
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


def _serialize_group_doc(doc):
    return json.loads(json_util.dumps(doc))


def _parse_group_object_id(group_id: str):
    try:
        return ObjectId(group_id)
    except Exception:
        return None


async def _resolve_group_members(user_ids):
    if not user_ids or not isinstance(user_ids, list):
        return None, "At least one member is required."

    object_ids = []
    for uid in user_ids:
        oid = _parse_group_object_id(str(uid))
        if not oid:
            return None, f"Invalid user id: {uid}"
        object_ids.append(oid)

    users_col = prop_db.users
    cursor = users_col.find({"_id": {"$in": object_ids}})
    found = {}
    async for user in cursor:
        found[str(user["_id"])] = user

    missing = [str(oid) for oid in object_ids if str(oid) not in found]
    if missing:
        return None, f"User(s) not found: {', '.join(missing)}"

    members = []
    for oid in object_ids:
        user = found[str(oid)]
        members.append({
            "_id": str(user["_id"]),
            "displayName": user.get("displayName") or "",
            "email": user.get("email") or "",
            "merchantId": user.get("merchantId") or "",
        })

    return members, None


async def _group_name_taken(name_key: str, exclude_id=None):
    groups_col = prop_db.groups
    query = {"nameKey": name_key}
    if exclude_id:
        query["_id"] = {"$ne": exclude_id}
    return await groups_col.find_one(query) is not None


@fastapi_app.get("/groups/users/search")
async def search_group_users(
    q: str = Query("", min_length=0),
    limit: int = Query(10, ge=1, le=25),
    exclude: str = Query(""),
):
    try:
        query_text = (q or "").strip()
        if len(query_text) < 2:
            return {"data": []}

        escaped = re.escape(query_text)
        regex = {"$regex": escaped, "$options": "i"}
        user_filter = {
            "$or": [
                {"displayName": regex},
                {"email": regex},
            ]
        }

        exclude_ids = []
        if exclude:
            for part in exclude.split(","):
                part = part.strip()
                if not part:
                    continue
                oid = _parse_group_object_id(part)
                if oid:
                    exclude_ids.append(oid)

        if exclude_ids:
            user_filter["_id"] = {"$nin": exclude_ids}

        users_col = prop_db.users
        cursor = (
            users_col.find(
                user_filter,
                {"displayName": 1, "email": 1, "merchantId": 1, "firebaseId": 1},
            )
            .sort("displayName", 1)
            .limit(limit)
        )

        results = []
        async for user in cursor:
            results.append({
                "_id": str(user["_id"]),
                "displayName": user.get("displayName") or "",
                "email": user.get("email") or "",
                "merchantId": user.get("merchantId") or "",
                "firebaseId": user.get("firebaseId") or "",
            })

        return {"data": results}

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@fastapi_app.get("/groups")
async def get_all_groups(
    page: int = Query(1, ge=1),
    page_size: int = Query(5, ge=1, le=100),
):
    try:
        groups_col = prop_db.groups
        skip = (page - 1) * page_size

        cursor = (
            groups_col.find({})
            .sort("_id", -1)
            .skip(skip)
            .limit(page_size)
        )

        results = []
        async for doc in cursor:
            results.append(_serialize_group_doc(doc))

        total = await groups_col.count_documents({})

        return {
            "page": page,
            "page_size": page_size,
            "total": total,
            "data": results,
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


async def _collect_merchant_ids_from_group_ids(group_ids):
    if not group_ids or not isinstance(group_ids, list):
        return None, "At least one group is required.", []

    object_ids = []
    for gid in group_ids:
        oid = _parse_group_object_id(str(gid))
        if not oid:
            return None, f"Invalid group id: {gid}", []
        object_ids.append(oid)

    groups_col = prop_db.groups
    cursor = groups_col.find({"_id": {"$in": object_ids}})
    found_groups = []
    merchant_ids = set()

    async for group in cursor:
        found_groups.append(group)
        for member in group.get("members") or []:
            merchant_id = member.get("merchantId")
            if merchant_id:
                merchant_ids.add(merchant_id)

    if len(found_groups) != len(object_ids):
        found_ids = {str(g["_id"]) for g in found_groups}
        missing = [str(oid) for oid in object_ids if str(oid) not in found_ids]
        return None, f"Group(s) not found: {', '.join(missing)}", []

    if not merchant_ids:
        return None, "Selected groups have no members with merchantId.", found_groups

    return list(merchant_ids), None, found_groups


def _parse_pid_value(pid_raw):
    try:
        return float(pid_raw)
    except (TypeError, ValueError):
        return None


@fastapi_app.get("/groups/search")
async def search_groups(
    q: str = Query("", min_length=0),
    limit: int = Query(500, ge=1, le=500),
    exclude: str = Query(""),
):
    try:
        groups_col = prop_db.groups
        query_text = (q or "").strip()

        group_filter = {}
        if query_text:
            escaped = re.escape(query_text)
            group_filter["name"] = {"$regex": escaped, "$options": "i"}

        exclude_ids = []
        if exclude:
            for part in exclude.split(","):
                part = part.strip()
                if not part:
                    continue
                oid = _parse_group_object_id(part)
                if oid:
                    exclude_ids.append(oid)

        if exclude_ids:
            group_filter["_id"] = {"$nin": exclude_ids}

        cursor = groups_col.find(group_filter, {"name": 1, "members": 1}).sort("name", 1)
        if query_text:
            cursor = cursor.limit(limit)

        results = []
        async for group in cursor:
            members = group.get("members") or []
            results.append({
                "_id": str(group["_id"]),
                "name": group.get("name") or "",
                "memberCount": len(members),
            })

        return {"data": results}

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@fastapi_app.post("/groups/share")
async def share_with_groups(payload: dict):
    try:
        share_type = (payload.get("shareType") or "").strip().lower()
        pid_raw = payload.get("pid")
        group_ids = payload.get("groupIds") or []

        if share_type not in SHARE_TYPE_INDICATORS:
            return {
                "error": "shareType must be 'property', 'contact', 'timetable', or 'cashflow'."
            }

        pid_value = _parse_pid_value(pid_raw)
        if pid_value is None:
            return {"error": "A valid PID is required."}

        merchant_ids, group_error, found_groups = await _collect_merchant_ids_from_group_ids(
            group_ids
        )
        if group_error:
            return {"error": group_error}

        indicator, label = SHARE_TYPE_INDICATORS[share_type]
        formdatas_col = prop_db.formdatas

        doc = await formdatas_col.find_one({
            "pid": pid_value,
            "indicator": indicator,
        })

        if not doc:
            return {"error": f"{label} not found for PID {pid_value}."}

        result = await formdatas_col.update_one(
            {"_id": doc["_id"]},
            {
                "$addToSet": {
                    "sharedWithMerchants": {"$each": merchant_ids},
                },
                "$set": {
                    "metadata.updatedAt": datetime.utcnow(),
                    "metadata.updatedBy": "console",
                },
            },
        )

        group_names = [g.get("name") or "" for g in found_groups]

        return {
            "message": f"{share_type.capitalize()} shared successfully with selected groups.",
            "pid": pid_value,
            "shareType": share_type,
            "indicator": indicator,
            "matched": True,
            "modified": result.modified_count > 0,
            "merchantIdsAdded": merchant_ids,
            "groups": group_names,
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@fastapi_app.get("/groups/{group_id}")
async def get_group(group_id: str):
    try:
        oid = _parse_group_object_id(group_id)
        if not oid:
            return {"error": "Invalid group id."}

        doc = await prop_db.groups.find_one({"_id": oid})
        if not doc:
            return {"error": "Group not found."}

        return _serialize_group_doc(doc)

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@fastapi_app.post("/groups")
async def create_group(payload: dict):
    try:
        name = (payload.get("name") or "").strip()
        user_ids = payload.get("userIds") or []

        if not name:
            return {"error": "Group name is required."}

        members, member_error = await _resolve_group_members(user_ids)
        if member_error:
            return {"error": member_error}

        name_key = name.lower()
        if await _group_name_taken(name_key):
            return {"error": "A group with this name already exists."}

        now = datetime.utcnow()
        doc = {
            "name": name,
            "nameKey": name_key,
            "members": members,
            "createdAt": now,
            "updatedAt": now,
        }

        result = await prop_db.groups.insert_one(doc)
        doc["_id"] = result.inserted_id

        return {
            "message": "Group created successfully.",
            "group": _serialize_group_doc(doc),
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@fastapi_app.put("/groups/{group_id}")
async def update_group(group_id: str, payload: dict):
    try:
        oid = _parse_group_object_id(group_id)
        if not oid:
            return {"error": "Invalid group id."}

        groups_col = prop_db.groups
        existing = await groups_col.find_one({"_id": oid})
        if not existing:
            return {"error": "Group not found."}

        name = (payload.get("name") or "").strip()
        user_ids = payload.get("userIds") or []

        if not name:
            return {"error": "Group name is required."}

        members, member_error = await _resolve_group_members(user_ids)
        if member_error:
            return {"error": member_error}

        name_key = name.lower()
        if await _group_name_taken(name_key, exclude_id=oid):
            return {"error": "A group with this name already exists."}

        update_doc = {
            "name": name,
            "nameKey": name_key,
            "members": members,
            "updatedAt": datetime.utcnow(),
        }

        await groups_col.update_one({"_id": oid}, {"$set": update_doc})

        existing.update(update_doc)
        return {
            "message": "Group updated successfully.",
            "group": _serialize_group_doc(existing),
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


@fastapi_app.delete("/groups/{group_id}")
async def delete_group(group_id: str):
    try:
        oid = _parse_group_object_id(group_id)
        if not oid:
            return {"error": "Invalid group id."}

        result = await prop_db.groups.delete_one({"_id": oid})

        if result.deleted_count == 0:
            return {"message": "Group not found."}

        return {
            "message": "Group deleted successfully.",
            "deleted": True,
        }

    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


def has_changes(existing, new_doc):
    if not existing:
        return True

    comparable_existing = {
        k: v for k, v in existing.items()
        if k not in ["_id", "createdAt", "updatedAt", "lastSharedAt", "lastSharedCount", "lastSharedAtUpdated"]
    }

    return comparable_existing != new_doc

def send_email(to: str, subject: str, body: str):
    """
    Send an email via Gmail SMTP.
    - to: recipient email address
    - subject: email subject
    - body: email body (plain text or HTML)
    """
    EMAIL_ADDRESS = os.getenv("EMAIL_ADDRESS")
    EMAIL_PASSWORD = os.getenv("EMAIL_APP_PASSWORD")
    if not EMAIL_ADDRESS or not EMAIL_PASSWORD:
        raise ValueError("Missing EMAIL_ADDRESS or EMAIL_APP_PASSWORD environment variables")

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = EMAIL_ADDRESS
    msg["To"] = to

    # Detect HTML content
    if "<" in body and ">" in body:
        msg.add_alternative(body, subtype="html")
    else:
        msg.set_content(body)

    # Open SMTP and send
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
        smtp.send_message(msg)

# --- Helper to send whatsapp messages (async) ---
async def send_whatsapp_message(to, message):
    url = f"https://graph.facebook.com/v21.0/{PHONE_NUMBER_ID}/messages"
    headers = {
        "Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "messaging_product": "whatsapp",
        "to": to,
        "text": {"body": message},
    }

    print("📤 Sending message to WhatsApp:", payload)
    async with httpx.AsyncClient() as client:
        resp = await client.post(url, headers=headers, json=payload)
        print("📤 send_whatsapp_message response:", resp.status_code, resp.text)
        return resp

def clean_activity_description(text: str) -> str:
    if not text:
        return text

    # Remove leading "Name (email, phone) wrote:" including multiline safety
    cleaned = re.sub(
        r"^[^\n]*?\([^)]*\)\s*wrote:\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    return cleaned.strip()


# --- Socket.IO event handlers (optional) ---
@sio.event
async def connect(sid, environ, auth=None):
    token = None
    if isinstance(auth, dict):
        token = auth.get("token") or auth.get("Authorization")
    if not token:
        query = environ.get("QUERY_STRING") or ""
        for part in query.split("&"):
            if part.startswith("token="):
                token = part.split("=", 1)[1]
                break
    if isinstance(token, str) and token.lower().startswith("bearer "):
        token = token[7:].strip()

    if not token:
        print("🔴 Socket.IO rejected (no token):", sid)
        raise ConnectionRefusedError("Authentication required")

    try:
        payload = decode_session_token(token)
        email = normalize_email(payload.get("email") or payload.get("sub"))
        if not email:
            raise ConnectionRefusedError("Invalid session")
        if not await is_superadmin(db, email):
            from services.console_auth import get_user_component_ids

            grants = set(await get_user_component_ids(db, email))
            if "messenger" not in grants:
                raise ConnectionRefusedError("No messenger access")
        await sio.save_session(sid, {"email": email})
    except HTTPException:
        print("🔴 Socket.IO rejected (bad token):", sid)
        raise ConnectionRefusedError("Invalid session") from None
    except ConnectionRefusedError:
        raise
    except Exception as exc:
        print("🔴 Socket.IO rejected:", sid, exc)
        raise ConnectionRefusedError("Authentication failed") from exc

    print("🟢 Socket.IO client connected:", sid, email)
    await sio.emit("info", {"msg": "connected"}, to=sid)

@sio.event
async def disconnect(sid):
    print("🔴 Socket.IO client disconnected:", sid)

# Wrap FastAPI app with Socket.IO ASGI app
asgi_app = socketio.ASGIApp(sio, other_asgi_app=fastapi_app)
app = asgi_app

if __name__ == "__main__":
    print("🚀 Starting server (ASGI app with Socket.IO and FastAPI)")
    uvicorn.run(asgi_app, host="0.0.0.0", port=8000)