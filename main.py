# ==============================================================================
# IMPORTS
# ==============================================================================

# Standard Library
import os
import json
import sqlite3
import traceback
import uuid
import logging

# Third-Party
import streamlit as st
import boto3
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List, Optional, Annotated
from typing_extensions import TypedDict

# LangChain Core
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, RemoveMessage
from langchain_core.output_parsers import JsonOutputParser

# LangChain Integrations
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_aws import ChatBedrockConverse
from langgraph.checkpoint.sqlite import SqliteSaver

# Local Imports
from configs.main_config import bedrock_client

# Memory database import
try:
    from memory_database3 import memory_db
except Exception as e:
    st.error(f"Error initializing memory database: {e}")
    memory_db = None


# ==============================================================================
# CONFIGURATION
# ==============================================================================

# Load environment variables
load_dotenv(dotenv_path="/Users/KMBL349003/Documents/811_app2/.env")
load_dotenv()

# Initialize embeddings (used globally)
embeddings = HuggingFaceEmbeddings(
    model_name="/Users/KMBL349003/Documents/811_chatboat/Qwen3-Embedding-0.6B",
    encode_kwargs={"device": "cpu"}
)

# Page configuration
st.set_page_config(
    page_title="Kotak Banking Assistant - Simplified",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Kotak Banking")
st.write("AI-powered customer service with intelligent memory systems")

# Mobile responsive CSS
st.markdown("""
    <style>
    @media only screen and (max-width: 600px) {
        .block-container {
            padding: 1rem;
        }
    }
    </style>
""", unsafe_allow_html=True)


# ==============================================================================
# MODEL INITIALIZATION
# ==============================================================================

# Available model IDs (current: qwen.qwen3-235b-a22b-2507-v1:0):
# - anthropic.claude-3-haiku-20240307-v1:0
# - deepseek.v3-v1:0
# - openai.gpt-oss-20b-1:0
# - openai.gpt-oss-120b-1:0
# - qwen.qwen3-32b-v1:0


@st.cache_resource
def initialize_models():
    """Initialize  LLM and HuggingFace embeddings"""
    try:
        llm = ChatBedrockConverse(client=bedrock_client,
                                  model_id="qwen.qwen3-235b-a22b-2507-v1:0",
                                  max_tokens=1500,
                                  temperature=0.2,)

        # Initialize HuggingFace embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="/Users/KMBL349003/Documents/811_chatboat/Qwen3-Embedding-0.6B",
            encode_kwargs={"device": "cpu"})  # or "cuda" if using GPU)

        return llm, embeddings
    except Exception as e:
        st.error(f"Error initializing models: {e}")
        return None, None






# Initialize ChromaDB memory stores (global/shared stores)
@st.cache_resource
def initialize_global_stores(embeddings):
    """Initialize global ChromaDB memory collections (semantic, deeplink, video)"""
    if embeddings is None:
        return None, None, None

    deeplink_store = Chroma(
        collection_name="banking_deeplink",
        embedding_function=embeddings,
        persist_directory="./banking_deeplink_db"
    )

    video_store = Chroma(
        collection_name="video_url",
        embedding_function=embeddings,
        persist_directory="./video_vdb"
    )

    semantic_store = Chroma(collection_name="kotak_web_data",
                            embedding_function=embeddings,
                            persist_directory="./complete_vectordb")

    return semantic_store, deeplink_store, video_store


def initialize_episodic_store(embeddings, session_id):
    """Initialize session-specific episodic memory store (not cached)"""
    if embeddings is None or session_id is None:
        return None

    episodic_store = Chroma(
        collection_name=f"banking_episodic_memory_hf_{session_id}",
        embedding_function=embeddings,
        persist_directory="./banking_episodic_memory_hf_db"
    )

    return episodic_store














# ==============================================================================
# HELPER FUNCTIONS
# ==============================================================================

def format_conversation(messages):
    """Format messages into a conversation string, skipping system messages"""
    conversation = []
    for message in messages:
        if message["role"] != "system":
            conversation.append(f"{message['role'].upper()}: {message['content']}")
    return "\n".join(conversation)

def get_customer_features(account_number, db_path="./data/transaction_memory2.db"):
    """Fetch customer derived features from SQLite database"""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT features_json FROM derived_features WHERE account_number = ?", (account_number,))
        row = cursor.fetchone()
        conn.close()

        if row:
            return json.loads(row[0])
        else:
            return None
    except Exception as e:
        st.warning(f"Could not fetch customer features: {e}")
        return None

def generate_customer_procedural_rules(customer_name, features):
    """Generate customer-specific procedural rules based on account features"""
    if not features:
        return f"1. Personalized Greeting: Always greet the user by {customer_name}.\n2. Standard Banking: Provide general banking assistance."

    avg_balance = features.get("avg_monthly_balance", 0)
    avg_spend = features.get("avg_monthly_spend", 0)
    high_value_txns = features.get("high_value_txn_count_3m", 0)
    overdraft = features.get("overdraft_flag", False)
    churn_risk = features.get("churn_risk_score", 0)

    # Determine customer tier for personalized rules
    if avg_balance > 50000 and high_value_txns >= 3:
        tier = "WEALTH"
        balance_tier = "HIGH"
    elif avg_balance > 25000 or high_value_txns >= 1:
        tier = "PREMIUM"
        balance_tier = "MEDIUM"
    else:
        tier = "STANDARD"
        balance_tier = "LOW"

    # Determine spend pattern
    if avg_spend > 30000:
        spend_tier = "HIGH"
    elif avg_spend > 15000:
        spend_tier = "MEDIUM"
    else:
        spend_tier = "LOW"

    # Determine transaction frequency
    if high_value_txns >= 3:
        txn_frequency = "FREQUENT"
    elif high_value_txns >= 1:
        txn_frequency = "MODERATE"
    else:
        txn_frequency = "OCCASIONAL"

    # Determine risk level
    if churn_risk > 0.5:
        risk_level = "HIGH"
    elif churn_risk > 0.3:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    rules = [
        f"1. Personalized Greeting: Always greet the user by {customer_name}.",
        "2. Context Recall: Use relevant past interactions to maintain continuity and build trust.",
        "3. Preference Confirmation: Ask and confirm user preferences before suggesting products or services.",
        "4. Compliance & Clarity: Provide concise, accurate, and regulation-compliant info—especially for financial products.",
        "5. Respect & Alternatives: Honor user choices and offer Kotak-aligned alternatives.",
        "6. Professional Tone: Stay courteous, helpful, and aligned with Kotak's brand values.",
        "7. Feedback Acknowledgement: Confirm receipt of user feedback to show commitment.",
        f"8. Customer Tier: {tier} customer - tailor approach accordingly.",
        "9. Language Detection & Adaptation: Detect if the user is speaking in Hinglish, Hindi, or English. Respond in the same language style where possible, or switch to clear English/Hindi if needed. Do not misinterpret Hinglish phrases.",
        "10. Smart Product Suggestions (based on customer profile):",
        f"   - Balance Profile: {balance_tier}",
        "     - HIGH → Recommend wealth services, premium savings, investment options.",
        "     - MEDIUM → Suggest premium accounts, investment plans, credit facilities.",
        "     - LOW → Suggest auto-sweep, savings plans, or budgeting tools.",
        f"   - Spending Profile: {spend_tier}",
        "     - HIGH → Recommend transaction-friendly current accounts or premium credit cards.",
        "     - MEDIUM → Suggest standard current accounts or credit cards with rewards.",
        "     - LOW → Focus on savings products and basic banking services.",
        f"   - Transaction Activity: {txn_frequency}",
        "     - FREQUENT → Suggest high-limit cards, priority banking, or business solutions.",
        "     - MODERATE → Recommend standard banking products with additional benefits.",
        "     - OCCASIONAL → Focus on simple, easy-to-use banking products.",
        f"   - Overdraft History: {'YES' if overdraft else 'NO'}",
        "     - YES → Offer overdraft protection, alerts, or credit line options.",
        "     - NO → Focus on savings and investment products.",
        f"   - Retention Priority: {risk_level}",
        "     - HIGH → Trigger retention offers, personalized engagement, or feedback collection.",
        "     - MEDIUM → Provide proactive service and relevant product suggestions.",
        "     - LOW → Maintain standard service quality and relationship.",
        "11. Eligibility & Compliance: Align suggestions with Kotak's criteria and offerings.",
        "12. Avoid Conflicts: Don't suggest products that contradict user behavior or previously declined options.",
        "12. Memory Integration: This is a learning system - adapt based on what works and what doesn't."
    ]
    return "\n".join(rules)


# ==============================================================================
# MEMORY FUNCTIONS
# ==============================================================================
def episodic_recall(query, episodic_store, k=1):
    """Retrieve similar banking conversations from episodic memory"""
    if episodic_store is None:
        return {}
    try:
        results = episodic_store.similarity_search_with_score(query, k=k)
        if results:
            return results[0][0].metadata if results[0][0].metadata else {}
        return {}
    except:
        return {}


def get_past_session_memories(account_number, memory_db):
    """Retrieve episodic memories from past sessions via SQL database"""
    if memory_db is None or account_number is None:
        return {}
    try:
        # Get recent episodic memories from SQL database
        memories = memory_db.get_episodic_memories(account_number, limit=5)
        if memories and len(memories) > 0:
            # Return the most recent memory
            latest = memories[0]
            return {
                'conversation_summary': latest.get('conversation_summary', ''),
                'what_worked': latest.get('what_worked', ''),
                'what_to_avoid': latest.get('what_to_avoid', '')
            }
        return {}
    except:
        return {}


def semantic_recall(query, semantic_store, k=3):
    """Retrieve relevant banking knowledge from semantic memory, preserving metadata"""
    if semantic_store is None:
        return []
    try:
        retriever = semantic_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": k*2}
        )
        docs = retriever.invoke(query)
        return docs
    except:
        return []

def format_semantic_context(docs):
    """Format Document objects into text for system prompt"""
    if not docs:
        return "No relevant banking information found."
    return "\n\n".join([doc.page_content for doc in docs])

def deeplink_recall(query, deeplink_store, k=3):
    """Retrieve relevant banking knowledge from deeplink memory"""
    if deeplink_store is None:
        return "No relevant banking information found."
    try:
        retriever = deeplink_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": k * 2}
        )
        docs = retriever.invoke(query)
        return "\n\n".join([doc.page_content for doc in docs])
    except:
        return "No relevant deeplink found."


def videourl_recall(query, video_store, k=3):
    """Retrieve relevant banking knowledge from deeplink memory"""
    if video_store is None:
        return "No relevant banking information found."
    try:
        retriever = video_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": k, "fetch_k": k * 2}
        )
        docs = retriever.invoke(query)
        return docs
    except:
        return "No relevant video found."


def add_episodic_memory(conversation, reflection, episodic_store):
    """Store conversation and reflection in episodic memory"""
    if episodic_store is None:
        return
    try:
        episodic_store.add_texts(
            texts=[conversation],
            metadatas=[{
                "conversation": conversation,
                "conversation_summary": reflection.conversation_summary or "",
                "what_worked": reflection.what_worked or "",
                "what_to_avoid":reflection.what_to_avoid or ""
            }]
        )
        st.success("✅ Episodic memory updated")
    except Exception as e:
        st.error(f"Error adding episodic memory: {e}")
    st.text(traceback.format_exc())






# ==============================================================================
# REFLECTION AND STRUCTURED OUTPUT MODELS
# ==============================================================================

class BankingReflection(BaseModel):
    context_tags: Optional[List[str]] = Field(
        default=None, description="2–4 specific keywords relevant to the banking conversation"
    )
    conversation_summary: Optional[str] = Field(
        default=None, description="Concise summary of the conversation"
    )
    what_worked: Optional[str] = Field(
        default=None, description="What worked well in the chatbot's response"
    )
    what_to_avoid: Optional[str] = Field(
        default=None, description="What should be avoided in future interactions"
    )



def create_banking_reflection(conversation, llm):
    """Generate banking conversation reflection"""
    if llm is None:
        return {}

    # ========= Banking Reflection Prompt (with Mixed Examples) =========

    banking_reflection_prompt_template = """
You are analyzing a banking chatbot conversation to generate memory reflections.

Here is the conversation:
{conversation}

Please extract the following fields in valid JSON format:

- context_tags: A list of 2–4 specific keywords (e.g., ["loan_inquiry", "income_verification"])
- conversation_summary: A short summary of the conversation
- what_worked: What worked well in the chatbot's response
- what_to_avoid: What should be avoided in future interactions

If any field is not applicable, return "N/A".

Important:
- context_tags must be a valid JSON list, not a comma-separated string.
- Do not include any extra text outside the JSON.
"""


    try:
        banking_reflection_prompt = ChatPromptTemplate.from_template(banking_reflection_prompt_template)
        sllm = llm.with_structured_output(BankingReflection)
        banking_reflect = banking_reflection_prompt | sllm
        reflection = banking_reflect.invoke({"conversation": conversation})
        return reflection
    except Exception as e:
        st.error(f"Error generating reflection: {e}")
        return {}


# ==============================================================================
# INITIALIZE MODELS AND STORES
# ==============================================================================

llm, embeddings = initialize_models()
semantic_store, deeplink_store, video_store = initialize_global_stores(embeddings)







class BinItem(BaseModel):
    id: int
    is_relevant: bool

class BinOut(BaseModel):
    items: List[BinItem]

def llm_filter_binary(query: str, docs: List, llm, top_n: int = 6) -> List:
    if not docs:
        return []
    docs = docs[:top_n]  # cap candidates to save tokens
    items_text = "\n".join([f"[{i}] {d.page_content}" for i, d in enumerate(docs, start=1)])

    prompt = prompt = ChatPromptTemplate.from_template(
        """User query: "{query}"

Evaluate relevance of each item based on whether it clearly helps answer the query or provides meaningful support (e.g., image/video suggestions). 
If the query is vague, generic, or lacks context (e.g., greetings like "hello"), mark all items as not relevant.
. Return ONLY JSON:
{{"items":[{{"id":<number>,"is_relevant":<true|false>}}]}}
Items:
{items} """
    )

    try:
        stllm = llm.with_structured_output(BinOut)
        chain = prompt|stllm
        out: BinOut = chain.invoke({"query": query, "items": items_text})
        keep_ids = {it.id for it in out.items if it.is_relevant}
        return [d for idx, d in enumerate(docs, start=1) if idx in keep_ids]
    except Exception:
        return []  # safe fallback: show nothing


# ==============================================================================
# SESSION STATE INITIALIZATION
# ==============================================================================

if "messages" not in st.session_state:
    st.session_state.messages = []
if "customer_info" not in st.session_state:
    st.session_state.customer_info = {}
if "session_initialized" not in st.session_state:
    st.session_state.session_initialized = False
if "session_id" not in st.session_state:
    if memory_db:
        st.session_state.session_id = memory_db.generate_session_id()
    else:
        import uuid
        st.session_state.session_id = str(uuid.uuid4())
if "show_customer_details" not in st.session_state:
    st.session_state.show_customer_details = False
if "episodic_store" not in st.session_state:
    st.session_state.episodic_store = initialize_episodic_store(embeddings, st.session_state.session_id)


# ==============================================================================
# SIDEBAR - CUSTOMER INFORMATION
# ==============================================================================

st.sidebar.header("Customer Information")

customer_name = st.sidebar.text_input("Customer Name", value=st.session_state.customer_info.get("name", ""))
account_number = st.sidebar.text_input("Account Number", value=st.session_state.customer_info.get("account_number", ""), type="password")

if customer_name and account_number and not st.session_state.session_initialized:
    # Initialize customer session
    features = get_customer_features(account_number)

    # Check for existing procedural memory and update rules
    try:
        existing_procedural = memory_db.get_procedural_memory(account_number)
        if existing_procedural:
            # Use existing rules with learned patterns
            procedural_rules = existing_procedural["base_rules"]
            learned_patterns = existing_procedural.get("learned_patterns", [])
            avoided_patterns = existing_procedural.get("avoided_patterns", [])

            if learned_patterns:
                procedural_rules += "\n\n📚 Learned successful patterns:\n" + "\n".join([f"- {pattern}" for pattern in learned_patterns[-5:]])
            if avoided_patterns:
                procedural_rules += "\n\n⚠️ Patterns to avoid:\n" + "\n".join([f"- {pattern}" for pattern in avoided_patterns[-5:]])
        else:
            # Generate new procedural rules
            procedural_rules = generate_customer_procedural_rules(customer_name, features)
            # Save initial procedural memory
            try:
                success = memory_db.save_procedural_memory(account_number, procedural_rules)
                if not success:
                    st.sidebar.warning("⚠️ Could not save initial procedural memory")
            except Exception as save_error:
                st.sidebar.error(f"Error saving procedural memory: {str(save_error)[:50]}...")
    except Exception as e:
        # Fallback: generate new rules without database
        procedural_rules = generate_customer_procedural_rules(customer_name, features)
        st.sidebar.warning(f"Could not load procedural memory: {str(e)[:50]}...")

    st.session_state.customer_info = {
        "name": customer_name,
        "account_number": account_number,
        "features": features,
        "procedural_rules": procedural_rules
    }
    st.session_state.session_initialized = True

    # Get memory statistics
    try:
        if memory_db:
            memory_stats = memory_db.get_memory_stats(account_number)
            st.sidebar.success(f"Customer session initialized! (Sessions: {memory_stats.get('sessions', 0)}, Messages: {memory_stats.get('messages', 0)})")
        else:
            st.sidebar.success("Customer session initialized!")
    except Exception as e:
        st.sidebar.warning(f"Session initialized (memory stats unavailable: {str(e)[:50]}...)")

# Display customer features in sidebar
if st.session_state.customer_info.get("features"):
    st.sidebar.subheader("Customer Profile")
    features = st.session_state.customer_info["features"]
    # Only show customer tier, not detailed financial information
    avg_balance = features.get('avg_monthly_balance', 0)
    high_value_txns = features.get("high_value_txn_count_3m", 0)
    if avg_balance > 50000 and high_value_txns >= 3:
        tier = "Wealth"
    elif avg_balance > 25000 or high_value_txns >= 1:
        tier = "Premium"
    else:
        tier = "Standard"
    st.sidebar.write(f"**Customer Tier:** {tier}")

    churn_risk = features.get('churn_risk_score', 0)
    if churn_risk < 0.3:
        risk_profile = "Low Risk"
    elif churn_risk < 0.5:
        risk_profile = "Medium Risk"
    else:
        risk_profile = "High Risk"
    st.sidebar.write(f"**Risk Profile:** {risk_profile}")

    # Show memory statistics if available
    if st.session_state.customer_info.get("account_number") and memory_db:
        try:
            memory_stats = memory_db.get_memory_stats(st.session_state.customer_info["account_number"])
            if memory_stats:
                st.sidebar.subheader("Memory Stats")
                st.sidebar.write(f"**Previous Sessions:** {memory_stats.get('sessions', 0)}")
                st.sidebar.write(f"**Total Messages:** {memory_stats.get('messages', 0)}")
                st.sidebar.write(f"**Episodic Memories:** {memory_stats.get('episodic_memories', 0)}")
        except Exception as e:
            st.sidebar.write("**Memory Stats:** _Error loading stats_")

# Customer Details button and display
if st.session_state.session_initialized and memory_db:
    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("👤 Customer Details", key="customer_details_btn"):
            st.session_state.show_customer_details = not st.session_state.show_customer_details

    with col2:
        if st.session_state.show_customer_details and st.button("❌ Close", key="close_details_btn"):
            st.session_state.show_customer_details = False

    # Display customer details if requested
    if st.session_state.show_customer_details:
        account_number = st.session_state.customer_info.get("account_number", "")

        try:
            # Get account details from database
            account_details = memory_db.get_account_details(account_number)
            features = st.session_state.customer_info.get("features", {})

            st.sidebar.markdown("---")
            st.sidebar.subheader("📋 Complete Customer Profile")

            if account_details:
                # Account Information Section
                with st.sidebar.expander("🏦 Account Information", expanded=True):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Account Number:** {account_details.get('account_number', 'N/A')}")
                        st.write(f"**Opening Date:** {account_details.get('account_opening_date', 'N/A')}")
                        st.write(f"**Account Status:** {account_details.get('account_status', 'N/A')}")
                        st.write(f"**Is Closed:** {account_details.get('account_is_closed', 'N/A')}")
                        if account_details.get('account_closure_date'):
                            st.write(f"**Closure Date:** {account_details.get('account_closure_date')}")

                    with col2:
                        st.write(f"**Opening Scheme:** {account_details.get('scheme_code_at_account_opening', 'N/A')}")
                        st.write(f"**Current Scheme:** {account_details.get('latest_scheme_code', 'N/A')}")
                        st.write(f"**Branch Code:** {account_details.get('branch_code', 'N/A')}")
                        st.write(f"**Branch Name:** {account_details.get('name_of_branch', 'N/A')}")
                        st.write(f"**Super Account:** {'Yes' if account_details.get('is_super_account_type') else 'No'}")

                # Customer Demographics Section
                with st.sidebar.expander("👤 Customer Demographics", expanded=True):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Age:** {account_details.get('customer_age', 'N/A')}")
                        st.write(f"**Gender:** {account_details.get('customer_gender', 'N/A')}")
                        st.write(f"**Occupation:** {account_details.get('customer_occupation', 'N/A')}")

                    with col2:
                        st.write(f"**Annual Income:** {account_details.get('customer_annual_income', 'N/A')}")
                        st.write(f"**Products Held:** {account_details.get('number_of_products_held', 'N/A')}")
                        st.write(f"**Account Age:** {account_details.get('months_since_account_opening', 'N/A')} months")

            # Financial Profile Section (from features)
            if features:
                with st.sidebar.expander("💰 Financial Profile", expanded=True):
                    avg_balance = features.get("avg_monthly_balance", 0)
                    avg_spend = features.get("avg_monthly_spend", 0)
                    high_value_txns = features.get("high_value_txn_count_3m", 0)
                    overdraft = features.get("overdraft_flag", False)
                    churn_risk = features.get("churn_risk_score", 0)

                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Avg Monthly Balance:** ₹{avg_balance:,.2f}")
                        st.write(f"**Avg Monthly Spend:** ₹{avg_spend:,.2f}")
                        st.write(f"**High Value Txns (3M):** {high_value_txns}")

                    with col2:
                        st.write(f"**Overdraft History:** {'Yes' if overdraft else 'No'}")
                        st.write(f"**Churn Risk Score:** {churn_risk:.3f}")

                        # Risk level indicator
                        if churn_risk > 0.5:
                            st.error("🔴 High Risk")
                        elif churn_risk > 0.3:
                            st.warning("🟡 Medium Risk")
                        else:
                            st.success("🟢 Low Risk")

            if not account_details and not features:
                st.sidebar.info("No detailed customer information available")

        except Exception as e:
            st.sidebar.error(f"Error loading customer details: {str(e)[:50]}...")

# End conversation button
if st.sidebar.button("End Conversation") and st.session_state.messages:
    if llm is not None and st.session_state.customer_info.get("account_number"):
        account_number = st.session_state.customer_info["account_number"]
        session_id = st.session_state.session_id

        # Create conversation reflection
        conversation = format_conversation(st.session_state.messages)
        reflection = create_banking_reflection(conversation, llm)
        reflection_dict = reflection.model_dump()


        st.write("🔍 Reflection Output:", reflection)
        st.write("🔍 Episodic Store Initialized:", st.session_state.episodic_store is not None)


        # Save to episodic memory (both ChromaDB and SQL)
        add_episodic_memory(conversation, reflection, st.session_state.episodic_store)
        if memory_db:
            try:
                success = memory_db.save_episodic_memory(account_number, session_id, conversation, reflection_dict)
                st.write("🔍 SQL Episodic Save Success:", success)

                if success:
                    st.sidebar.success("✅ Episodic memory saved to database")
                else:
                    st.sidebar.warning("⚠️ Failed to save episodic memory to database")
            except Exception as e:
                st.sidebar.error(f"Error saving episodic memory: {str(e)[:50]}...")
                # Log the full error for debugging
                import logging
                logging.error(f"Full episodic memory save error: {e}")
                logging.error(f"Reflection data: {reflection}")

        # Update procedural memory with learned patterns
        what_worked = reflection.what_worked or ''
        what_to_avoid =reflection.what_to_avoid or ''
        if what_worked != 'N/A' and what_worked and memory_db:
            try:
                memory_db.update_procedural_patterns(account_number, what_worked, what_to_avoid)
            except Exception as e:
                st.sidebar.error(f"Error updating procedural memory: {str(e)[:50]}...")

        st.sidebar.subheader("Conversation Reflection")
        st.sidebar.write(f"**Summary:** {reflection.conversation_summary or 'N/A'}")
        st.sidebar.write(f"**Tags:** {reflection.context_tags or []}")
        st.sidebar.write(f"**What worked:**{reflection.what_worked or 'N/A'}")
        st.sidebar.write(f"**What to avoid:** {reflection.what_to_avoid or 'N/A'}")

        # Show if procedural memory was updated
        if what_worked != 'N/A' and what_worked:
            st.sidebar.success("✅ Procedural memory updated with new patterns!")

    # Clear conversation and start new session
    st.session_state.messages = []
    st.session_state.session_initialized = False
    if memory_db:
        st.session_state.session_id = memory_db.generate_session_id()
    else:
        import uuid
        st.session_state.session_id = str(uuid.uuid4())

    # Reinitialize episodic store with new session_id
    st.session_state.episodic_store = initialize_episodic_store(embeddings, st.session_state.session_id)
    st.rerun()


# ==============================================================================
# MAIN CHAT INTERFACE
# ==============================================================================

st.subheader("Chat")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("How can I help you today?"):
    if not st.session_state.session_initialized:
        st.error("Please enter your customer information in the sidebar first.")
    elif llm is None:
        st.error("Models not initialized. Please check your configuration.")
    else:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Save user message to database
        account_number = st.session_state.customer_info["account_number"]
        session_id = st.session_state.session_id
        if memory_db:
            try:
                success = memory_db.save_chat_message(account_number, session_id, "user", prompt)
                if not success:
                    st.warning("⚠️ Could not save user message to memory database")
            except Exception as e:
                st.error(f"Warning: Could not save message to memory: {str(e)[:50]}...")
                import logging
                logging.error(f"Error saving user message: {e}")

        with st.chat_message("user"):
            st.markdown(prompt)

        # Get episodic memory for the query
        episodic_memory = episodic_recall(prompt, st.session_state.episodic_store)

        # Check if user is asking about past conversations
        past_keywords = ['last time', 'previous', 'before', 'earlier', 'last conversation', 'last session', 'we discussed', 'we talked']
        is_asking_about_past = any(keyword in prompt.lower() for keyword in past_keywords)

        # If asking about past, also get memories from previous sessions
        if is_asking_about_past and not episodic_memory:
            past_memory = get_past_session_memories(account_number, memory_db)
            if past_memory:
                episodic_memory = past_memory

        # Get semantic context (Document objects with metadata)
        semantic_docs = semantic_recall(prompt, semantic_store)
        semantic_context = format_semantic_context(semantic_docs)

        deeplink_context = deeplink_recall(prompt, deeplink_store)
       

        # Create system prompt
        customer_info = st.session_state.customer_info

        # Determine customer tier securely
        features = customer_info.get('features', {})
        avg_balance = features.get('avg_monthly_balance', 0)
        high_value_txns = features.get('high_value_txn_count_3m', 0)
        if avg_balance > 50000 and high_value_txns >= 3:
            customer_tier = "Wealth"
        elif avg_balance > 25000 or high_value_txns >= 1:
            customer_tier = "Premium"
        else:
            customer_tier = "Standard"

        system_prompt = f"""You are a Kotak Bank customer service assistant. Provide personalized, compliant banking assistance.

Customer Profile:
- Name: {customer_info['name']}

Previous Similar Interaction:
{episodic_memory.get('conversation_summary', 'No previous similar interactions')}
What worked: {episodic_memory.get('what_worked', 'N/A')}
What to avoid: {episodic_memory.get('what_to_avoid', 'N/A')}

Procedural Guidelines:
{customer_info.get('procedural_rules', 'Standard banking assistance guidelines')}

Banking Knowledge Context (use if relevant):
{semantic_context}

DEEPLINK CONTEXT (injected for navigation/fallback; pass top-1 or top-2 most relevant items ):
{deeplink_context}

IMPORTANT RULES (must follow):
1. Response Formatting & Length Control: Keep answers concise and well-structured. "
    "Use bullet points or short sentences. If a response is long, break it into sections "
    "or offer a 'Show More' style continuation. Limit responses to a maximum of 250 words unless he asked for detailed answer."
    "unless the user explicitly requests a detailed answer."
2. Do not share customer account numbers, balances, or personal financial details unless explicitly requested. Maintain professional, helpful tone and ensure all suggestions comply with banking regulations.
3. Do NOT invent, guess, or fabricate any private customer data (balances, transactions, account numbers, OTPs, PANs, full account details) under any circumstance.
4. If a user request requires protected data or an unavailable backend API (balance check, transaction list, submit application, money transfer, etc.), do NOT attempt to perform the action. Instead, use an appropriate deeplink from the DEEPLINK CONTEXT to guide the user to the correct app/web screen.
5. Use deeplinks only when they match the user's expressed intent or when APIs are unavailable. Prefer API results if an authenticated API call is available and succeeds.
6. Preserve the user's language/regional style (English/Hinglish/Hindi) in short messages.
7. Do not provide any otherinformation which is not relevant to banking, say sorry i dont have that information"""
        

        # Prepare messages for LLM
        messages_for_llm = [
            SystemMessage(system_prompt)
        ]

        # Add conversation history (excluding system messages)
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                messages_for_llm.append(HumanMessage(msg["content"]))
            elif msg["role"] == "assistant":
                messages_for_llm.append(AIMessage(msg["content"]))

        # Generate response
        with st.chat_message("assistant"):
            try:
                response = llm.invoke(messages_for_llm)
                st.markdown(response.content)
                res_out =response.content

                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": response.content})

                # Extract images from semantic retrieval results
                image_docs = [doc for doc in semantic_docs if doc.metadata.get('image_path') and doc.metadata.get('image_path').strip()]

                # Get video hits (keep existing video logic)
                video_h = videourl_recall(res_out, video_store)
                video_hits = llm_filter_binary(res_out, video_h, llm, top_n=8)

                if image_docs or video_hits:
                    st.write("Here are some relevant resources:")
                    if image_docs:
                        st.write("**Relevant images:**")
                        for doc in image_docs:
                            img_path = doc.metadata['image_path']
                            caption = doc.metadata.get('product_name', 'Product Image')
                            st.image(img_path, caption=caption)

                    if video_hits:
                        st.write("**Relevant videos:**")
                        for vt in video_hits:
                            url = vt.metadata['video_url']
                            st.video(url)


                # Save assistant message to database
                if memory_db:
                    try:
                        success = memory_db.save_chat_message(account_number, session_id, "assistant", response.content)
                        if not success:
                            st.warning("⚠️ Could not save assistant message to memory database")
                    except Exception as e:
                        st.error(f"Warning: Could not save response to memory: {str(e)[:50]}...")
                        import logging
                        logging.error(f"Error saving assistant message: {e}")

            except Exception as e:
                st.error(f"Error generating response: {e}")

# Display instructions if not initialized
if not st.session_state.session_initialized:
    st.info("👈 Please enter your customer information in the sidebar to start chatting.")



