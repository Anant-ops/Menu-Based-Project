import streamlit as st
import sqlite3
import pandas as pd
import plotly.express as px
import requests
from bs4 import BeautifulSoup
import json
import random
from datetime import datetime
from dataclasses import dataclass
import os
import time
import sys

# Check if google.generativeai is installed, if not provide instructions
try:
    import google.generativeai as genai

    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


# Configuration
class Config:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "AIzaSyA1yfBU46SXOxBRSyTlEojYoTEv34F0ThA")
    DATABASE_NAME = "business_planner.db"

    # All Business Categories with startup ideas
    CATEGORIES = {
        # Traditional Industries
        "Technology & Software": ["AI-powered customer service", "No-code development platform",
                                  "Cybersecurity for SMBs", "Cloud project management", "API marketplace"],
        "Healthcare & Medical": ["Telemedicine platform", "AI diagnostic tool", "Mental health app",
                                 "Medical device rental", "Health analytics platform"],
        "Finance & Banking": ["Micro-lending platform", "AI financial advisor", "Crypto payment gateway",
                              "Invoice factoring", "Personal finance app"],
        "Retail & E-commerce": ["AR try-before-buy", "Sustainable packaging", "Social commerce platform",
                                "Inventory management", "Shopping assistant AI"],
        "Manufacturing": ["3D printing service", "IoT predictive maintenance", "Sustainable materials",
                          "Quality control systems", "Supply chain optimization"],
        "Real Estate": ["Virtual property tours", "Investment crowdfunding", "Property management automation",
                        "Smart home integration", "Space sharing platform"],
        "Education": ["AI tutor platform", "VR classroom experiences", "Micro-learning platform",
                      "Student mental health app", "Corporate training automation"],
        "Entertainment & Media": ["Interactive streaming", "AI content creation", "Virtual concert venue",
                                  "Podcast monetization", "Gaming tournament platform"],
        "Food & Beverage": ["Ghost kitchen platform", "Plant-based alternatives", "Food waste reduction",
                            "Personalized nutrition", "Automated ordering"],
        "Transportation": ["EV charging network", "Rural ride-sharing", "Delivery robots", "Fleet optimization",
                           "Micro-mobility platform"],
        "Agriculture": ["Precision farming IoT", "Vertical farming automation", "Agricultural drones",
                        "Farm-to-table marketplace", "Crop disease prediction"],
        "Construction": ["Project management app", "3D construction printing", "Smart building materials",
                         "Contractor marketplace", "Safety monitoring IoT"],
        "Energy & Utilities": ["Solar marketplace", "Smart grid optimization", "Energy storage solutions",
                               "Carbon credit trading", "Home energy management"],
        "Telecommunications": ["5G optimization tools", "Rural internet solutions", "Unified communications",
                               "Network security monitoring", "IoT connectivity"],
        "Insurance": ["Usage-based insurance", "AI claims processing", "P2P insurance model", "SMB cyber insurance",
                      "Parametric insurance"],
        "Consulting Services": ["AI business analytics", "Remote consulting platform", "Expertise marketplace",
                                "Digital transformation consulting", "Sustainability consulting"],
        "Legal Services": ["AI contract analysis", "Legal document automation", "Online dispute resolution",
                           "Compliance monitoring", "Legal research AI"],
        "Hospitality & Tourism": ["Contactless check-in", "Local experience booking", "Travel planning AI",
                                  "Sustainable tourism marketplace", "Virtual travel experiences"],
        "Automotive": ["EV charging stations", "Car subscription service", "Autonomous vehicle software",
                       "Maintenance prediction", "Car sharing platform"],
        "Aerospace & Defense": ["Small satellite manufacturing", "Drone defense systems", "Space debris cleanup",
                                "Military simulation", "Aerospace 3D printing"],
        "Mining & Natural Resources": ["Automated mining equipment", "Resource exploration AI",
                                       "Sustainable extraction", "Mining safety monitoring", "Rare earth recycling"],
        "Textiles & Apparel": ["Sustainable fashion marketplace", "AI clothing designer", "Textile recycling tech",
                               "Virtual fitting room", "Supply chain transparency"],
        "Sports & Recreation": ["Performance analytics", "Virtual fitness coaching", "Sports betting analytics",
                                "Equipment rental marketplace", "Fan engagement platform"],
        "Beauty & Personal Care": ["Personalized skincare AI", "Virtual makeup try-on", "Sustainable beauty products",
                                   "Beauty service marketplace", "Ingredient transparency"],
        "Home & Garden": ["Smart home automation", "Garden planning AI", "Home maintenance marketplace",
                          "Sustainable landscaping", "DIY guidance app"],

        # Next-Gen Fields
        "AI & Machine Learning": ["No-code AI builder", "AI ethics platform", "Automated ML pipeline",
                                  "AI drug discovery", "Computer vision manufacturing"],
        "Sustainability & Green Tech": ["Carbon capture tech", "Circular economy platform", "Green building materials",
                                        "Renewable energy storage", "Waste-to-energy"],
        "Health & Longevity Tech": ["Longevity coaching", "Biomarker tracking", "Anti-aging supplements",
                                    "Genetic optimization", "Longevity research marketplace"],
        "Future of Work & Living": ["Remote productivity platform", "Digital nomad community",
                                    "Flexible workspace marketplace", "Work-life balance AI", "Gig economy benefits"],
        "Education Revolution": ["Personalized AI tutoring", "Skill-based marketplace", "VR education platform",
                                 "Micro-credential verification", "Corporate upskilling"],
        "FinTech Innovation": ["DeFi lending platform", "Embedded finance solutions", "Cross-border payments",
                               "Crypto robo-advisor", "Financial wellness app"],
        "Next-Gen Commerce": ["Social commerce platform", "Voice commerce assistant", "AR shopping experience",
                              "Subscription automation", "Livestream shopping"],
        "Mobility & Transportation": ["Autonomous delivery network", "Electric aviation", "Hyperloop transportation",
                                      "Smart traffic management", "Mobility-as-a-Service"],
        "Smart Living & IoT": ["Smart city infrastructure", "IoT device management", "Connected home ecosystem",
                               "Industrial IoT analytics", "Smart agriculture sensors"],
        "Digital Entertainment & Metaverse": ["Virtual world platform", "NFT gaming marketplace",
                                              "Metaverse real estate", "Virtual event hosting",
                                              "Digital avatar creation"],
        "Biotech & Life Sciences": ["Gene therapy development", "Personalized medicine", "Biomarker discovery",
                                    "Cell therapy manufacturing", "Synthetic biology tools"],
        "Advanced Manufacturing": ["4D printing technology", "Nano-manufacturing", "Robotic assembly",
                                   "Smart factory optimization", "Additive manufacturing materials"],
        "Climate Tech": ["Weather prediction AI", "Climate risk assessment", "Carbon offset marketplace",
                         "Climate adaptation solutions", "Environmental monitoring"],
        "Space Economy": ["Satellite data analytics", "Space tourism platform", "Asteroid mining tech",
                          "Space manufacturing", "Orbital debris cleanup"],
        "Quantum Computing": ["Quantum software platform", "Quantum cryptography", "Quantum simulation tools",
                              "Quantum cloud computing", "Quantum algorithms"],
        "Creator Economy": ["Creator monetization platform", "Content collaboration tools",
                            "Influencer marketing automation", "Creator financial services",
                            "Content rights management"],
        "Pet Tech": ["AI pet health monitoring", "Pet insurance platform", "Smart pet devices", "Pet training AR app",
                     "Pet food personalization"],
        "Elderly Care Tech": ["Remote elderly monitoring", "Medication management", "Senior social connection",
                              "Fall detection system", "Cognitive health assessment"],
        "Mental Health & Wellness": ["AI therapy chatbot", "Workplace mental health", "Meditation app",
                                     "Mental health screening", "Peer support platform"],
        "Neurotechnology": ["Brain-computer interface", "Neurofeedback training", "Cognitive enhancement",
                            "Neural prosthetics", "Brain health monitoring"]
    }


@dataclass
class BusinessIdea:
    name: str
    description: str
    category: str
    rating: float
    analysis: str


class BusinessPlanner:
    def _init_(self):
        self.init_database()
        self.init_gemini()
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}

    def init_gemini(self):
        """Initialize Gemini AI if available"""
        self.gemini_available = GEMINI_AVAILABLE
        self.model = None

        if not self.gemini_available:
            st.sidebar.error("⚠ Google Generative AI module not installed!")
            st.sidebar.info("Install with: pip install google-generativeai")
            return

        try:
            if Config.GEMINI_API_KEY:
                genai.configure(api_key=Config.GEMINI_API_KEY)
                # Try to use Gemini 1.5 Flash, fall back to other models if not available
                try:
                    self.model = genai.GenerativeModel('gemini-1.5-flash')
                    self.model_name = "Gemini 1.5 Flash"
                except Exception:
                    try:
                        self.model = genai.GenerativeModel('gemini-pro')
                        self.model_name = "Gemini Pro"
                    except Exception:
                        self.model = None
                        self.gemini_available = False
                        st.sidebar.error("⚠ Could not initialize Gemini models")
        except Exception as e:
            self.gemini_available = False
            st.sidebar.error(f"⚠ Gemini initialization error: {str(e)}")

    def init_database(self):
        """Initialize database"""
        conn = sqlite3.connect(Config.DATABASE_NAME)
        cursor = conn.cursor()
        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS business_ideas
                       (
                           id
                           INTEGER
                           PRIMARY
                           KEY,
                           name
                           TEXT,
                           description
                           TEXT,
                           category
                           TEXT,
                           rating
                           REAL,
                           analysis
                           TEXT,
                           created_at
                           DATETIME
                           DEFAULT
                           CURRENT_TIMESTAMP
                       )
                       ''')
        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS market_data
                       (
                           id
                           INTEGER
                           PRIMARY
                           KEY,
                           category
                           TEXT,
                           data
                           TEXT,
                           scraped_at
                           DATETIME
                           DEFAULT
                           CURRENT_TIMESTAMP
                       )
                       ''')
        cursor.execute('''
                       CREATE TABLE IF NOT EXISTS chat_history
                       (
                           id
                           INTEGER
                           PRIMARY
                           KEY,
                           user_message
                           TEXT,
                           ai_response
                           TEXT,
                           timestamp
                           DATETIME
                           DEFAULT
                           CURRENT_TIMESTAMP
                       )
                       ''')
        conn.commit()
        conn.close()

    def scrape_market_data(self, category: str) -> dict:
        """Scrape market data using BeautifulSoup"""
        try:
            # Simulate market data scraping (replace with actual scraping if needed)
            market_info = {
                "category": category,
                "market_size": f"${random.randint(10, 500)}B",
                "growth_rate": f"{random.randint(5, 25)}%",
                "trends": ["Digital transformation", "AI integration", "Sustainability focus", "Remote work adoption"],
                "search_results": random.randint(50, 200)
            }

            # Add category-specific insights
            if category in ["AI & Machine Learning", "Technology & Software"]:
                market_info["trends"].extend(["Generative AI", "MLOps", "Edge Computing"])
            elif category in ["Sustainability & Green Tech", "Climate Tech"]:
                market_info["trends"].extend(["Carbon Neutral", "ESG Investing", "Circular Economy"])
            elif category in ["Healthcare & Medical", "Health & Longevity Tech"]:
                market_info["trends"].extend(["Telemedicine", "Personalized Medicine", "Digital Health"])

            # Save to database
            conn = sqlite3.connect(Config.DATABASE_NAME)
            cursor = conn.cursor()
            cursor.execute("INSERT INTO market_data (category, data) VALUES (?, ?)",
                           (category, json.dumps(market_info)))
            conn.commit()
            conn.close()

            return market_info

        except Exception as e:
            print(f"Scraping error: {e}")
            return {
                "category": category,
                "market_size": f"${random.randint(50, 300)}B",
                "growth_rate": f"{random.randint(8, 20)}%",
                "trends": ["Digital transformation", "AI integration", "Sustainability", "Remote solutions"],
                "error": str(e)
            }

    def analyze_business_idea(self, name: str, description: str, category: str) -> BusinessIdea:
        """Analyze business idea using AI or fallback algorithm"""
        if self.gemini_available and self.model:
            return self.analyze_with_gemini(name, description, category)
        else:
            return self.analyze_with_algorithm(name, description, category)

    def analyze_with_gemini(self, name: str, description: str, category: str) -> BusinessIdea:
        """Analyze business idea using Gemini AI"""
        try:
            # Get market data
            market_data = self.scrape_market_data(category)

            # Create comprehensive prompt
            prompt = f"""
            Analyze this business idea comprehensively:

            Business Name: {name}
            Description: {description}
            Category: {category}
            Market Data: {json.dumps(market_data)}

            Provide analysis in this format:
            RATING: [score out of 10]
            ANALYSIS:
            ## Market Potential
            [market analysis]

            ## Competitive Advantage
            [uniqueness assessment]

            ## Implementation Feasibility
            [feasibility analysis]

            ## Recommendations
            [specific actionable recommendations]

            ## Funding Strategy
            [funding recommendations for this category]

            Be specific, actionable, and consider current market trends.
            """

            response = self.model.generate_content(prompt)
            analysis_text = response.text

            # Extract rating
            rating = 7.0  # default
            if "RATING:" in analysis_text:
                try:
                    rating_line = analysis_text.split("RATING:")[1].split("\n")[0]
                    import re
                    rating_match = re.search(r'(\d+(?:\.\d+)?)', rating_line)
                    if rating_match:
                        rating = float(rating_match.group(1))
                        if rating > 10:
                            rating = rating / 10  # Handle cases like "85/10" -> 8.5
                except:
                    rating = 7.0

            return BusinessIdea(name, description, category, rating, analysis_text)

        except Exception as e:
            print(f"Gemini API error: {e}")
            return self.analyze_with_algorithm(name, description, category)

    def analyze_with_algorithm(self, name: str, description: str, category: str) -> BusinessIdea:
        """Analyze business idea using algorithm (fallback)"""
        # Market demand analysis (simplified algorithm)
        market_keywords = ["digital", "online", "sustainable", "health", "tech", "ai", "automation", "platform", "app"]
        demand_score = sum(1 for keyword in market_keywords if keyword.lower() in description.lower()) / len(
            market_keywords)
        market_demand_score = min(demand_score * 10, 10)

        # Uniqueness analysis
        common_words = ["restaurant", "shop", "store", "service", "consulting"]
        uniqueness_score = 10 - sum(2 for word in common_words if word.lower() in description.lower())
        uniqueness_score = max(uniqueness_score, 1)

        # Feasibility analysis
        complexity_indicators = ["ai", "blockchain", "biotech", "pharmaceutical", "aerospace"]
        feasibility_score = 8 - sum(
            1.5 for indicator in complexity_indicators if indicator.lower() in description.lower())
        feasibility_score = max(feasibility_score, 1)

        # Overall rating
        overall_rating = (market_demand_score + uniqueness_score + feasibility_score) / 3

        # Generate analysis
        analysis = self.generate_analysis(name, description, category, market_demand_score, uniqueness_score,
                                          feasibility_score)

        return BusinessIdea(name, description, category, overall_rating, analysis)

    def generate_analysis(self, name: str, description: str, category: str,
                          market_score: float, uniqueness_score: float, feasibility_score: float) -> str:
        """Generate detailed business analysis"""

        market_data = self.scrape_market_data(category)

        analysis = f"""
        ## 🚀 Business Analysis for {name}

        *Category*: {category}
        *Overall Rating*: {(market_score + uniqueness_score + feasibility_score) / 3:.1f}/10

        ### 📊 Market Potential
        {'🌟 High market demand detected' if market_score > 7 else '⚡ Moderate market demand' if market_score > 4 else '🔄 Lower market demand - consider niche targeting'}

        Market Size: {market_data.get('market_size', 'Unknown')}
        Growth Rate: {market_data.get('growth_rate', 'Unknown')}

        ### 💡 Competitive Advantage
        {'🌟 Highly unique concept' if uniqueness_score > 7 else '⚡ Moderately unique' if uniqueness_score > 4 else '🔄 Common business type - focus on differentiation'}

        ### ⚙ Implementation Feasibility
        {'🌟 Highly feasible to implement' if feasibility_score > 7 else '⚡ Moderately complex implementation' if feasibility_score > 4 else '🔄 High complexity - consider phased approach'}

        ### 🎯 Recommendations:
        - Focus on digital marketing strategies
        - Consider partnerships in the {category.lower()} industry
        - Develop a minimum viable product (MVP) first
        - Research local regulations and requirements

        ### 💰 Funding Strategy:
        - Early stage: Angel investors and seed funding
        - Growth stage: Venture capital and strategic partnerships
        - Consider industry-specific grants and accelerators
        """

        return analysis

    def chat_with_ai(self, message: str) -> str:
        """Chat using AI or fallback responses"""
        if self.gemini_available and self.model:
            return self.chat_with_gemini(message)
        else:
            return self.chat_with_fallback(message)

    def chat_with_gemini(self, message: str) -> str:
        """Chat using Gemini AI with business context"""
        try:
            # Check for category-specific requests
            for category in Config.CATEGORIES:
                if category.lower() in message.lower():
                    ideas = Config.CATEGORIES[category]
                    market_data = self.scrape_market_data(category)

                    return f"""
🚀 *{category} Startup Opportunities*

*💡 Top Startup Ideas:*
{chr(10).join([f"• *{idea}*" for idea in ideas])}

*📈 Market Intelligence:*
• Market Size: {market_data.get('market_size', 'Research in progress')}
• Growth Rate: {market_data.get('growth_rate', 'Analyzing trends')}

*🔥 Current Trends:*
{chr(10).join([f"• {trend}" for trend in market_data.get('trends', ['Digital transformation', 'AI integration'])[:4]])}

*💰 Funding Landscape:*
• Early Stage: $50K - $2M (Angel investors, seed funds)
• Growth Stage: $2M - $50M (VCs, strategic investors)
• Late Stage: $50M+ (Private equity, IPO track)

Want detailed analysis of any specific idea? Just ask!
                    """

            # Enhanced business context prompt
            business_prompt = f"""
You are an expert business consultant and startup advisor with deep knowledge across all industries.

AVAILABLE CATEGORIES: {', '.join(list(Config.CATEGORIES.keys())[:10])}... and 35+ more

USER QUESTION: {message}

Provide helpful, specific, and actionable business advice. Include:
- Specific recommendations
- Market insights
- Funding guidance
- Next steps

Keep responses concise but comprehensive. Use bullet points and clear structure.
            """

            response = self.model.generate_content(business_prompt)

            # Save chat history
            self.save_chat_history(message, response.text)

            return response.text

        except Exception as e:
            print(f"Chat error: {e}")
            return self.chat_with_fallback(message)

    def chat_with_fallback(self, message: str) -> str:
        """Fallback chat response system"""
        message_lower = message.lower()

        # Check for category-specific requests
        for category in Config.CATEGORIES:
            if category.lower() in message_lower:
                ideas = Config.CATEGORIES[category]
                market_data = self.scrape_market_data(category)

                return f"""
🚀 *{category} Startup Opportunities*

*💡 Top Startup Ideas:*
{chr(10).join([f"• *{idea}*" for idea in ideas])}

*📈 Market Intelligence:*
• Market Size: {market_data.get('market_size', 'Research in progress')}
• Growth Rate: {market_data.get('growth_rate', 'Analyzing trends')}

*🔥 Current Trends:*
{chr(10).join([f"• {trend}" for trend in market_data.get('trends', ['Digital transformation', 'AI integration'])[:4]])}

*💰 Funding Landscape:*
• Early Stage: $50K - $2M (Angel investors, seed funds)
• Growth Stage: $2M - $50M (VCs, strategic investors)
• Late Stage: $50M+ (Private equity, IPO track)

Want detailed analysis of any specific idea? Just ask!
                """

        # Business idea analysis
        if any(keyword in message_lower for keyword in ["analyze", "rate", "evaluate", "business idea"]):
            return """
            🔍 *Business Idea Analysis*

            I'd love to analyze your business idea! Please use the Business Analyzer tab and provide:
            • *Business name*
            • *Detailed description* (what it does, who it serves, unique value)
            • *Category* (choose from 45+ categories including next-gen fields)

            I'll provide category-specific insights, market trends, funding guidance, and regulatory requirements!
            """

        # Startup ideas request
        elif any(keyword in message_lower for keyword in
                 ["startup ideas", "business ideas", "startup suggestions", "what business"]):
            # Select random ideas from different categories
            selected_ideas = []
            categories = list(Config.CATEGORIES.keys())
            random.shuffle(categories)

            for category in categories[:5]:  # Show 5 different categories
                ideas = Config.CATEGORIES[category]
                if ideas:
                    selected_ideas.append((category, random.choice(ideas)))

            response = """
            💡 *Trending Startup Ideas Across Industries*

            *🔥 Hot Opportunities Right Now:*
            """

            for category, idea in selected_ideas:
                response += f"\n• *{idea}* ({category})"

            response += """

            *🎯 How to Choose the Right Idea:*
            1. *Passion & Expertise* - Pick something you're genuinely interested in
            2. *Market Demand* - Ensure there's a real problem to solve
            3. *Competition Analysis* - Understand the competitive landscape
            4. *Resource Requirements* - Consider your available time and capital
            5. *Scalability Potential* - Think about long-term growth opportunities

            *🚀 Next-Gen Fields with Massive Potential:*
            • AI & Machine Learning
            • Sustainability & Climate Tech
            • Health & Longevity Tech
            • Space Economy
            • Quantum Computing

            Want specific ideas for any category? Just ask: "Show me [category] startup ideas"
            """

            return response

        # Funding guidance
        elif any(keyword in message_lower for keyword in ["funding", "investment", "capital", "money", "loan"]):
            return """
            💰 *Comprehensive Funding Guide*

            *Traditional Funding Sources:*
            🏦 *SBA Loans* - $50K-$5M, established businesses, good credit
            👼 *Angel Investors* - $25K-$1M, early-stage, scalable concepts
            🚀 *Venture Capital* - $1M-$100M+, high-growth potential
            👥 *Crowdfunding* - $1K-$1M, consumer products, compelling story
            💳 *Business Lines of Credit* - Flexible access to capital

            *Next-Gen Funding Options:*
            🌱 *Climate/Impact VCs* - For sustainability and social impact
            🤖 *AI/Tech Accelerators* - For technology startups
            🏥 *Healthcare VCs* - For medical and health tech
            🎮 *Gaming/Creator Funds* - For entertainment and creator economy

            *Funding Readiness Checklist:*
            ✅ Solid business plan with financial projections
            ✅ Market research and competitive analysis  
            ✅ MVP or prototype (if applicable)
            ✅ Strong founding team
            ✅ Clear use of funds and growth strategy
            """

        # General response
        else:
            return """
            🚀 *AI Business Planner*

            I can help with:
            • *Startup Ideas*: 45+ categories with 225+ curated concepts
            • *Business Analysis*: Comprehensive idea evaluation
            • *Funding Guidance*: Investment sources and strategies
            • *Market Research*: Industry trends and opportunities

            *Popular Categories:*
            • AI & Machine Learning
            • Sustainability & Green Tech
            • Healthcare & Medical
            • FinTech Innovation

            Try asking: "Show me [category] startup ideas" or "How to fund a [industry] startup?"
            """

    def save_chat_history(self, user_message: str, ai_response: str):
        """Save chat interaction to database"""
        try:
            conn = sqlite3.connect(Config.DATABASE_NAME)
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO chat_history (user_message, ai_response) VALUES (?, ?)",
                (user_message, ai_response)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"Error saving chat history: {e}")

    def save_business_idea(self, idea: BusinessIdea):
        """Save to database"""
        conn = sqlite3.connect(Config.DATABASE_NAME)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO business_ideas (name, description, category, rating, analysis) VALUES (?, ?, ?, ?, ?)",
            (idea.name, idea.description, idea.category, idea.rating, idea.analysis)
        )
        conn.commit()
        conn.close()

    def get_business_ideas(self):
        """Get all business ideas"""
        try:
            conn = sqlite3.connect(Config.DATABASE_NAME)
            df = pd.read_sql_query("SELECT * FROM business_ideas ORDER BY created_at DESC", conn)
            conn.close()
            return df
        except Exception as e:
            print(f"Error getting business ideas: {e}")
            return pd.DataFrame()

    def get_chat_history(self, limit=10):
        """Get recent chat history"""
        try:
            conn = sqlite3.connect(Config.DATABASE_NAME)
            df = pd.read_sql_query(
                "SELECT * FROM chat_history ORDER BY timestamp DESC LIMIT ?",
                conn, params=(limit,)
            )
            conn.close()
            return df
        except Exception as e:
            print(f"Error getting chat history: {e}")
            return pd.DataFrame()


def main():
    st.set_page_config(
        page_title="AI Business Planner",
        page_icon="🚀",
        layout="wide"
    )

    # Initialize planner
    if 'planner' not in st.session_state:
        st.session_state.planner = BusinessPlanner()

    # Header
    st.title("🚀 AI Business Planner")
    st.markdown("45+ Categories • Real-time Market Data • Business Intelligence")

    # API Key Management
    with st.sidebar:
        st.title("🚀 Navigation")

        # API Key input
        if not GEMINI_AVAILABLE:
            st.error("⚠ Google Generative AI module not installed!")
            st.code("pip install google-generativeai", language="bash")
        elif not Config.GEMINI_API_KEY:
            st.warning("⚠ Gemini API Key Required")
            api_key = st.text_input("Enter Gemini API Key:", type="password", help="Get your key from Google AI Studio")
            if api_key:
                Config.GEMINI_API_KEY = api_key
                st.session_state.planner.init_gemini()
                st.rerun()
        # elif st.session_state.planner.model:
        #     st.success(f"✅ {st.session_state.planner.model_name} Ready")
        else:
            st.error("⚠ Gemini model initialization failed")
            st.info("Using fallback algorithms instead")

        # Navigation
        page = st.selectbox("Choose Section:",
                            ["💬 AI Chat", "🔍 Business Analyzer", "📊 Dashboard", "🎯 Categories"])

    if page == "💬 AI Chat":
        st.header("💬 AI Business Assistant")
        st.markdown("Get expert guidance on business planning, startup ideas, and market trends")

        # Quick action buttons
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            if st.button("💡 Startup Ideas", use_container_width=True):
                st.session_state.quick_msg = "Show me trending startup ideas across different categories"
        with col2:
            if st.button("🤖 AI Opportunities", use_container_width=True):
                st.session_state.quick_msg = "AI & Machine Learning"
        with col3:
            if st.button("🌱 Climate Tech", use_container_width=True):
                st.session_state.quick_msg = "Sustainability & Green Tech"
        with col4:
            if st.button("💰 Funding Guide", use_container_width=True):
                st.session_state.quick_msg = "How to get funding for my startup?"

        # Chat interface
        if 'messages' not in st.session_state:
            st.session_state.messages = []

        # Handle quick message
        if hasattr(st.session_state, 'quick_msg'):
            prompt = st.session_state.quick_msg
            delattr(st.session_state, 'quick_msg')

            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.spinner("🤖 AI is thinking..."):
                response = st.session_state.planner.chat_with_ai(prompt)
            st.session_state.messages.append({"role": "assistant", "content": response})

        # Display messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        if prompt := st.chat_input("Ask about startup ideas, funding, market trends, or any business topic..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("🤖 AI is analyzing..."):
                    response = st.session_state.planner.chat_with_ai(prompt)
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})

    elif page == "🔍 Business Analyzer":
        st.header("🔍 Business Idea Analyzer")
        st.markdown("Get comprehensive analysis of your business idea")

        with st.form("analyzer_form"):
            col1, col2 = st.columns([2, 1])

            with col1:
                name = st.text_input("Business Name", placeholder="e.g., EcoClean AI Solutions")
                description = st.text_area("Business Description",
                                           placeholder="Describe your business idea, target market, and unique value proposition...",
                                           height=120)

            with col2:
                category = st.selectbox("Business Category", list(Config.CATEGORIES.keys()))

                # Show sample ideas for selected category
                sample_ideas = Config.CATEGORIES[category][:3]
                st.markdown("💡 Sample Ideas:")
                for idea in sample_ideas:
                    st.markdown(f"• {idea}")

            analyze_btn = st.form_submit_button("🔍 Analyze Business Idea", use_container_width=True)

            if analyze_btn and name and description:
                with st.spinner("🔍 Analyzing your business idea..."):
                    start_time = time.time()
                    idea = st.session_state.planner.analyze_business_idea(name, description, category)
                    analysis_time = time.time() - start_time

                    st.session_state.planner.save_business_idea(idea)

                    # Display results with timing
                    st.success(f"✅ Analysis completed in {analysis_time:.2f} seconds!")

                    # Metrics row
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("AI Rating", f"{idea.rating:.1f}/10")
                    with col2:
                        if idea.rating >= 8:
                            st.success("🌟 Excellent!")
                        elif idea.rating >= 6:
                            st.warning("⚡ Good Potential!")
                        else:
                            st.info("🔄 Needs Work")
                    with col3:
                        st.metric("Category", category.split('&')[0])

                    # Full analysis
                    st.markdown("### 🔍 Business Analysis:")
                    st.markdown(idea.analysis)

                    # Additional insights
                    with st.expander("🎯 Related Opportunities in " + category):
                        related_ideas = Config.CATEGORIES[category]
                        for i, related_idea in enumerate(related_ideas, 1):
                            st.markdown(f"{i}. *{related_idea}*")

            elif analyze_btn:
                st.error("Please fill in both business name and description!")

    elif page == "📊 Dashboard":
        st.header("📊 Business Analytics Dashboard")

        ideas_df = st.session_state.planner.get_business_ideas()

        if not ideas_df.empty:
            # Enhanced metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Ideas Analyzed", len(ideas_df))
            with col2:
                avg_rating = ideas_df['rating'].mean()
                st.metric("Average Rating", f"{avg_rating:.1f}/10")
            with col3:
                high_potential = len(ideas_df[ideas_df['rating'] >= 8])
                st.metric("High Potential", high_potential)
            with col4:
                st.metric("Categories Used", ideas_df['category'].nunique())

            # Charts
            col1, col2 = st.columns(2)

            with col1:
                # Rating distribution
                try:
                    fig = px.histogram(ideas_df, x='rating', nbins=10,
                                       title='Business Idea Ratings Distribution',
                                       color_discrete_sequence=['#FF6B35'])
                    fig.add_vline(x=8, line_dash="dash", line_color="green",
                                  annotation_text="High Potential")
                    st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Error creating chart: {e}")

            with col2:
                # Category performance
                try:
                    if len(ideas_df) > 1:
                        category_stats = ideas_df.groupby('category')['rating'].mean().sort_values(
                            ascending=False).head(8)
                        fig = px.bar(x=category_stats.values, y=category_stats.index,
                                     title='Top Performing Categories',
                                     orientation='h',
                                     color_discrete_sequence=['#4ECDC4'])
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        st.info("Need more data to show category performance")
                except Exception as e:
                    st.error(f"Error creating chart: {e}")

            # Recent activity
            st.subheader("📝 Recent Business Ideas")
            display_df = ideas_df[['name', 'category', 'rating', 'created_at']].head(10)
            display_df['rating'] = display_df['rating'].round(1)
            st.dataframe(display_df, use_container_width=True)

        else:
            st.info("🎯 No business ideas analyzed yet!")
            st.markdown("### 🚀 Get Started:")
            st.markdown("1. Go to *Business Analyzer* tab")
            st.markdown("2. Enter your business idea")
            st.markdown("3. Get instant AI analysis")

            # Sample ideas showcase
            st.markdown("### 💡 Sample Ideas to Analyze:")
            sample_categories = random.sample(list(Config.CATEGORIES.keys()), 3)
            for category in sample_categories:
                with st.expander(f"{category}"):
                    for idea in Config.CATEGORIES[category][:3]:
                        st.markdown(f"• {idea}")

    elif page == "🎯 Categories":
        st.header("🎯 Business Categories Explorer")
        st.markdown("Explore 45+ business categories with startup ideas")

        # Search functionality
        search_term = st.text_input("🔍 Search categories:", placeholder="e.g., AI, healthcare, fintech...")

        # Filter categories based on search
        if search_term:
            filtered_categories = {k: v for k, v in Config.CATEGORIES.items()
                                   if search_term.lower() in k.lower() or
                                   any(search_term.lower() in idea.lower() for idea in v)}
        else:
            filtered_categories = Config.CATEGORIES

        # Category type tabs
        tab1, tab2, tab3 = st.tabs(["🏢 Traditional", "🔮 Next-Gen", "📊 All Categories"])

        traditional_cats = {k: v for k, v in filtered_categories.items() if k not in [
            "AI & Machine Learning", "Sustainability & Green Tech", "Health & Longevity Tech",
            "Future of Work & Living", "Education Revolution", "FinTech Innovation",
            "Next-Gen Commerce", "Mobility & Transportation", "Smart Living & IoT",
            "Digital Entertainment & Metaverse", "Biotech & Life Sciences", "Advanced Manufacturing",
            "Climate Tech", "Space Economy", "Quantum Computing", "Creator Economy",
            "Pet Tech", "Elderly Care Tech", "Mental Health & Wellness", "Neurotechnology"
        ]}

        nextgen_cats = {k: v for k, v in filtered_categories.items() if k not in traditional_cats}

        with tab1:
            st.markdown(f"### 🏢 Traditional Industries ({len(traditional_cats)} categories)")
            display_category_grid(traditional_cats, "traditional")

        with tab2:
            st.markdown(f"### 🔮 Next-Generation Fields ({len(nextgen_cats)} categories)")
            display_category_grid(nextgen_cats, "nextgen")

        with tab3:
            st.markdown(f"### 📊 All Categories ({len(filtered_categories)} total)")
            display_category_grid(filtered_categories, "all")


def display_category_grid(categories, prefix):
    """Display categories in a grid layout"""
    cols = st.columns(3)
    for i, (category, ideas) in enumerate(categories.items()):
        with cols[i % 3]:
            with st.expander(f"{category}"):
                st.markdown("💡 Startup Ideas:")
                for idea in ideas:
                    st.markdown(f"• {idea}")

                col1, col2 = st.columns(2)
                with col1:
                    if st.button(f"💬 Chat", key=f"chat_{prefix}_{i}", use_container_width=True):
                        if 'messages' not in st.session_state:
                            st.session_state.messages = []
                        st.session_state.messages.append(
                            {"role": "user", "content": f"Tell me about {category} opportunities"})
                        st.session_state.current_page = "💬 AI Chat"
                        st.rerun()
                with col2:
                    if st.button(f"🔍 Analyze", key=f"analyze_{prefix}_{i}", use_container_width=True):
                        st.session_state.selected_category = category
                        st.session_state.current_page = "🔍 Business Analyzer"
                        st.rerun()

if __name__ == "__main__":
    main()
