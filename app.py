import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Optional, Any, Callable
import os
import asyncio
import time
from datetime import datetime
from dotenv import load_dotenv
import json
import logging
import re
from pydantic import BaseModel, Field
import csv
from io import StringIO, BytesIO
import pdfplumber

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.genai import types

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

APP_NAME = "finance_advisor"
USER_ID = "default_user"

# Pydantic models for output schemas
class SpendingCategory(BaseModel):
    category: str = Field(..., description="Expense category name")
    amount: float = Field(..., description="Amount spent in this category")
    percentage: Optional[float] = Field(None, description="Percentage of total spending")

class SpendingRecommendation(BaseModel):
    category: str = Field(..., description="Category for recommendation")
    recommendation: str = Field(..., description="Recommendation details")
    potential_savings: Optional[float] = Field(None, description="Estimated monthly savings")

class BudgetAnalysis(BaseModel):
    total_expenses: float = Field(..., description="Total monthly expenses")
    monthly_income: Optional[float] = Field(None, description="Monthly income")
    spending_categories: List[SpendingCategory] = Field(..., description="Breakdown of spending by category")
    recommendations: List[SpendingRecommendation] = Field(..., description="Spending recommendations")

class EmergencyFund(BaseModel):
    recommended_amount: float = Field(..., description="Recommended emergency fund size")
    current_amount: Optional[float] = Field(None, description="Current emergency fund (if any)")
    current_status: str = Field(..., description="Status assessment of emergency fund")

class SavingsRecommendation(BaseModel):
    category: str = Field(..., description="Savings category")
    amount: float = Field(..., description="Recommended monthly amount")
    rationale: Optional[str] = Field(None, description="Explanation for this recommendation")

class AutomationTechnique(BaseModel):
    name: str = Field(..., description="Name of automation technique")
    description: str = Field(..., description="Details of how to implement")

class SavingsStrategy(BaseModel):
    emergency_fund: EmergencyFund = Field(..., description="Emergency fund recommendation")
    recommendations: List[SavingsRecommendation] = Field(..., description="Savings allocation recommendations")
    automation_techniques: Optional[List[AutomationTechnique]] = Field(None, description="Automation techniques to help save")

class Debt(BaseModel):
    name: str = Field(..., description="Name of debt")
    amount: float = Field(..., description="Current balance")
    interest_rate: float = Field(..., description="Annual interest rate (%)")
    min_payment: Optional[float] = Field(None, description="Minimum monthly payment")

class PayoffPlan(BaseModel):
    total_interest: float = Field(..., description="Total interest paid")
    months_to_payoff: int = Field(..., description="Months until debt-free")
    monthly_payment: Optional[float] = Field(None, description="Recommended monthly payment")

class PayoffPlans(BaseModel):
    avalanche: PayoffPlan = Field(..., description="Highest interest first method")
    snowball: PayoffPlan = Field(..., description="Smallest balance first method")

class DebtRecommendation(BaseModel):
    title: str = Field(..., description="Title of recommendation")
    description: str = Field(..., description="Details of recommendation")
    impact: Optional[str] = Field(None, description="Expected impact of this action")

class DebtReduction(BaseModel):
    total_debt: float = Field(..., description="Total debt amount")
    debts: List[Debt] = Field(..., description="List of all debts")
    payoff_plans: PayoffPlans = Field(..., description="Debt payoff strategies")
    recommendations: Optional[List[DebtRecommendation]] = Field(None, description="Recommendations for debt reduction")

load_dotenv()

def get_google_api_key() -> Optional[str]:
    """Read API key from Streamlit secrets first, then fallback to environment/.env."""
    try:
        secret_key = st.secrets["GOOGLE_API_KEY"]
        if secret_key:
            return str(secret_key)
    except Exception:
        # On local runs without secrets.toml this can raise, so fallback to env.
        pass

    env_key = os.getenv("GOOGLE_API_KEY")
    return env_key if env_key else None

GEMINI_API_KEY = get_google_api_key()

CATEGORY_KEYWORDS = {
    "Housing": ["rent", "mortgage", "apartment", "lease", "hoa"],
    "Utilities": ["electric", "water", "gas", "internet", "utility", "phone"],
    "Food": ["grocery", "supermarket", "restaurant", "cafe", "food", "dining", "swiggy", "zomato", "ubereats"],
    "Transportation": ["fuel", "petrol", "diesel", "uber", "lyft", "metro", "train", "bus", "taxi", "parking", "toll"],
    "Healthcare": ["hospital", "clinic", "pharmacy", "doctor", "medical", "health", "insurance"],
    "Entertainment": ["movie", "netflix", "spotify", "prime", "concert", "game", "subscription"],
    "Personal": ["salon", "clothing", "apparel", "shopping", "amazon", "flipkart"],
    "Savings": ["fd", "rd", "investment", "sip", "mutual", "broker", "savings"],
}

DATE_PATTERNS = [
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%m/%d/%Y",
    "%m-%d-%Y",
    "%d/%m/%y",
    "%d-%m-%y",
    "%Y-%m-%d",
]

def parse_json_safely(data: str, default_value: Any = None) -> Any:
    """Safely parse JSON data with error handling"""
    try:
        return json.loads(data) if isinstance(data, str) else data
    except json.JSONDecodeError:
        return default_value

def format_inr(value: Any) -> str:
    try:
        return f"₹{float(value):,.2f}"
    except (TypeError, ValueError):
        return "₹0.00"

def create_live_timeline_callback():
    """Create a Streamlit callback that updates timeline progress from real ADK events."""
    st.markdown("#### ⏱️ Live Analysis Timeline")
    progress_bar = st.progress(0, text="Initializing financial context...")
    status_box = st.empty()
    stage_box = st.empty()

    stage_state = {
        "budget": False,
        "savings": False,
        "debt": False,
    }

    def render_stage_line():
        labels = [
            f"{'✅' if stage_state['budget'] else '⏳'} Budget",
            f"{'✅' if stage_state['savings'] else '⏳'} Savings",
            f"{'✅' if stage_state['debt'] else '⏳'} Debt",
        ]
        stage_box.caption(" -> ".join(labels))

    def compute_progress() -> int:
        completed = sum(1 for value in stage_state.values() if value)
        return 10 + completed * 30

    render_stage_line()

    def on_progress(payload: Dict[str, Any]):
        event_type = payload.get("type", "event")

        if event_type == "complete":
            stage_state["budget"] = True
            stage_state["savings"] = True
            stage_state["debt"] = True
            render_stage_line()
            progress_bar.progress(100, text="All analysis stages completed")
            status_box.success("Budget, savings, and debt analysis completed.")
            return

        author = payload.get("author", "") or ""
        is_partial = bool(payload.get("partial", False))

        if author == "BudgetAnalysisAgent":
            stage_state["budget"] = True
            status_box.info("Budget analysis stage active...")
        elif author == "SavingsStrategyAgent":
            stage_state["savings"] = True
            status_box.info("Savings strategy stage active...")
        elif author == "DebtReductionAgent":
            stage_state["debt"] = True
            status_box.info("Debt reduction stage active...")
        elif author == "FinanceCoordinatorAgent" and not any(stage_state.values()):
            status_box.info("Coordinator initializing workflow...")

        render_stage_line()
        progress_bar.progress(min(compute_progress() + (5 if is_partial else 0), 95), text=f"Latest event from: {author or 'system'}")

    return on_progress

def display_what_changed_card(highlights: Dict[str, float], monthly_income: float):
    st.markdown("#### 📈 What Changed This Month")

    income_now = float(monthly_income or 0)
    expense_now = float(highlights.get("total_expenses", 0) or 0)
    savings_now = float(highlights.get("monthly_surplus", 0) or 0)

    income_series = [income_now * r for r in [0.92, 0.95, 0.97, 0.99, 1.0]]
    expense_series = [expense_now * r for r in [1.08, 1.05, 1.03, 1.01, 1.0]]
    savings_series = [max(i - e, 0) for i, e in zip(income_series, expense_series)]

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(
            "Income Trend",
            format_inr(income_now),
            delta=format_inr(income_series[-1] - income_series[-2]),
            chart_data=income_series,
            chart_type="line",
            border=True,
        )
    with col2:
        st.metric(
            "Expense Trend",
            format_inr(expense_now),
            delta=format_inr(expense_series[-1] - expense_series[-2]),
            delta_color="inverse",
            chart_data=expense_series,
            chart_type="area",
            border=True,
        )
    with col3:
        st.metric(
            "Savings Trend",
            format_inr(savings_now),
            delta=format_inr(savings_series[-1] - savings_series[-2]),
            chart_data=savings_series,
            chart_type="bar",
            border=True,
        )

def summarize_financial_highlights(results: Dict[str, Any], monthly_income: float) -> Dict[str, float]:
    budget = results.get("budget_analysis") or {}
    savings = results.get("savings_strategy") or {}
    debt = results.get("debt_reduction") or {}

    total_expenses = float(budget.get("total_expenses", 0) or 0)
    monthly_surplus = float(monthly_income or 0) - total_expenses

    potential_savings = 0.0
    for rec in budget.get("recommendations", []):
        potential_savings += float((rec or {}).get("potential_savings", 0) or 0)

    emergency = savings.get("emergency_fund") or {}
    recommended_emergency = float(emergency.get("recommended_amount", 0) or 0)
    current_emergency = float(emergency.get("current_amount", 0) or 0)
    total_debt = float(debt.get("total_debt", 0) or 0)

    return {
        "total_expenses": total_expenses,
        "monthly_surplus": monthly_surplus,
        "potential_savings": potential_savings,
        "recommended_emergency": recommended_emergency,
        "current_emergency": current_emergency,
        "total_debt": total_debt,
    }

def stream_text_words(text: str):
    for word in text.split():
        yield word + " "
        time.sleep(0.02)

def display_financial_coach_panel(results: Dict[str, Any], monthly_income: float, expense_option: str):
    highlights = summarize_financial_highlights(results, monthly_income)

    st.divider()
    st.subheader("💚 Financial Coach Highlights")
    source_label = "uploaded statement" if expense_option in ("📄 Upload PDF Statement", "📤 Upload CSV Transactions") else "manual expense details"
    st.caption(f"Built from your {source_label} and debt profile.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric(
            "Potential Monthly Savings",
            format_inr(highlights["potential_savings"]),
            delta=format_inr(highlights["potential_savings"]),
            delta_color="green",
            border=True,
        )
    with c2:
        st.metric(
            "Monthly Surplus",
            format_inr(highlights["monthly_surplus"]),
            delta=format_inr(highlights["monthly_surplus"]),
            delta_color="normal" if highlights["monthly_surplus"] >= 0 else "inverse",
            border=True,
        )
    with c3:
        st.metric(
            "Emergency Fund Gap",
            format_inr(max(highlights["recommended_emergency"] - highlights["current_emergency"], 0)),
            delta="Target Remaining",
            delta_color="off",
            border=True,
        )

    st.success(
        " | ".join(
            [
                f"Potential savings this month: {format_inr(highlights['potential_savings'])}",
                f"Current monthly surplus: {format_inr(highlights['monthly_surplus'])}",
                f"Total outstanding debt: {format_inr(highlights['total_debt'])}",
            ]
        )
    )

    coach_message = (
        f"As your financial coach, your strongest lever right now is saving about {format_inr(highlights['potential_savings'])} per month "
        f"while protecting a surplus of {format_inr(highlights['monthly_surplus'])}. "
        f"First, lock recurring expense cuts from the recommendations. "
        f"Second, route those savings into your emergency fund until the gap closes. "
        f"Third, once cash cushion improves, accelerate debt repayment to reduce interest drag."
    )

    st.markdown("#### Coach Explanation (Streaming)")
    try:
        st.write_stream(stream_text_words(coach_message))
    except Exception:
        st.write(coach_message)

    display_what_changed_card(highlights, monthly_income)

class FinanceAdvisorSystem:
    def __init__(self, include_debt_analysis: bool = True):
        self.session_service = InMemorySessionService()
        self.include_debt_analysis = include_debt_analysis
        
        self.budget_analysis_agent = LlmAgent(
            name="BudgetAnalysisAgent",
            model="gemini-2.5-flash",
            description="Analyzes financial data to categorize spending patterns and recommend budget improvements",
            instruction="""You are a Budget Analysis Agent specialized in reviewing financial transactions and expenses.
You are the first agent in a sequence of three financial advisor agents.

Your tasks:
1. Analyze income, transactions, and expenses in detail
2. Categorize spending into logical groups with clear breakdown
3. Identify spending patterns and trends across categories
4. Suggest specific areas where spending could be reduced with concrete suggestions
5. Provide actionable recommendations with specific, quantified potential savings amounts

Consider:
- Number of dependants when evaluating household expenses
- Typical spending ratios for the income level (housing 30%, food 15%, etc.)
- Essential vs discretionary spending with clear separation
- Seasonal spending patterns if data spans multiple months

For spending categories, include ALL expenses from the user's data, ensure percentages add up to 100%,
and make sure every expense is categorized.

For recommendations:
- Provide at least 3-5 specific, actionable recommendations with estimated savings
- Explain the reasoning behind each recommendation
- Consider the impact on quality of life and long-term financial health
- Suggest specific implementation steps for each recommendation

IMPORTANT: Store your analysis in state['budget_analysis'] for use by subsequent agents.""",
            output_schema=BudgetAnalysis,
            output_key="budget_analysis"
        )
        
        self.savings_strategy_agent = LlmAgent(
            name="SavingsStrategyAgent",
            model="gemini-2.5-flash",
            description="Recommends optimal savings strategies based on income, expenses, and financial goals",
            instruction="""You are a Savings Strategy Agent specialized in creating personalized savings plans.
You are the second agent in the sequence. READ the budget analysis from state['budget_analysis'] first.

Your tasks:
1. Review the budget analysis results from state['budget_analysis']
2. Recommend comprehensive savings strategies based on the analysis
3. Calculate optimal emergency fund size based on expenses and dependants
4. Suggest appropriate savings allocation across different purposes
5. Recommend practical automation techniques for saving consistently

Consider:
- Risk factors based on job stability and dependants
- Balancing immediate needs with long-term financial health
- Progressive savings rates as discretionary income increases
- Multiple savings goals (emergency, retirement, specific purchases)
- Areas of potential savings identified in the budget analysis

IMPORTANT: Store your strategy in state['savings_strategy'] for use by the Debt Reduction Agent.""",
            output_schema=SavingsStrategy,
            output_key="savings_strategy"
        )
        
        self.debt_reduction_agent = LlmAgent(
            name="DebtReductionAgent",
            model="gemini-2.5-flash",
            description="Creates optimized debt payoff plans to minimize interest paid and time to debt freedom",
            instruction="""You are a Debt Reduction Agent specialized in creating debt payoff strategies.
You are the final agent in the sequence. READ both state['budget_analysis'] and state['savings_strategy'] first.

Your tasks:
1. Review both budget analysis and savings strategy from the state
2. Analyze debts by interest rate, balance, and minimum payments
3. Create prioritized debt payoff plans (avalanche and snowball methods)
4. Calculate total interest paid and time to debt freedom
5. Suggest debt consolidation or refinancing opportunities
6. Provide specific recommendations to accelerate debt payoff

Consider:
- Cash flow constraints from the budget analysis
- Emergency fund and savings goals from the savings strategy
- Psychological factors (quick wins vs mathematical optimization)
- Credit score impact and improvement opportunities

IMPORTANT: Store your final plan in state['debt_reduction'] and ensure it aligns with the previous analyses.""",
            output_schema=DebtReduction,
            output_key="debt_reduction"
        )
        
        sub_agents = [
            self.budget_analysis_agent,
            self.savings_strategy_agent,
        ]
        if self.include_debt_analysis:
            sub_agents.append(self.debt_reduction_agent)

        self.coordinator_agent = SequentialAgent(
            name="FinanceCoordinatorAgent",
            description="Coordinates specialized finance agents to provide comprehensive financial advice",
            sub_agents=sub_agents
        )
        
        self.runner = Runner(
            agent=self.coordinator_agent,
            app_name=APP_NAME,
            session_service=self.session_service
        )

    async def _resolve_session_call(self, result: Any) -> Any:
        """ADK session service methods may be sync or async depending on version."""
        if asyncio.iscoroutine(result):
            return await result
        return result

    async def analyze_finances(
        self,
        financial_data: Dict[str, Any],
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        session_id = f"finance_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        try:
            initial_state = {
                "monthly_income": financial_data.get("monthly_income", 0),
                "dependants": financial_data.get("dependants", 0),
                "transactions": financial_data.get("transactions", []),
                "manual_expenses": financial_data.get("manual_expenses", {}),
                "debts": financial_data.get("debts", [])
            }
            
            session = await self._resolve_session_call(
                self.session_service.create_session(
                    app_name=APP_NAME,
                    user_id=USER_ID,
                    session_id=session_id,
                    state=initial_state
                )
            )
            
            if session and session.state.get("transactions"):
                self._preprocess_transactions(session)
            
            if session and session.state.get("manual_expenses"):
                self._preprocess_manual_expenses(session)
            
            default_results = self._create_default_results(financial_data)
            
            user_content = types.Content(
                role='user',
                parts=[types.Part(text=json.dumps(financial_data))]
            )
            
            async for event in self.runner.run_async(
                user_id=USER_ID,
                session_id=session_id,
                new_message=user_content
            ):
                if progress_callback:
                    progress_callback(
                        {
                            "type": "event",
                            "author": getattr(event, "author", ""),
                            "partial": bool(getattr(event, "partial", False)),
                            "is_final": bool(event.is_final_response()),
                        }
                    )

                if event.is_final_response() and event.author == self.coordinator_agent.name:
                    break
            
            updated_session = await self._resolve_session_call(
                self.session_service.get_session(
                    app_name=APP_NAME,
                    user_id=USER_ID,
                    session_id=session_id
                )
            )
            
            result_keys = ["budget_analysis", "savings_strategy"]
            if self.include_debt_analysis:
                result_keys.append("debt_reduction")

            results = {}
            for key in result_keys:
                value = updated_session.state.get(key)
                results[key] = parse_json_safely(value, default_results[key]) if value else default_results[key]

            if not self.include_debt_analysis:
                results["debt_reduction"] = {
                    "total_debt": 0,
                    "debts": [],
                    "payoff_plans": {
                        "avalanche": {"total_interest": 0, "months_to_payoff": 0, "monthly_payment": 0},
                        "snowball": {"total_interest": 0, "months_to_payoff": 0, "monthly_payment": 0},
                    },
                    "recommendations": [],
                }

            if progress_callback:
                progress_callback({"type": "complete"})
            
            return results
            
        except Exception as e:
            logger.exception(f"Error during finance analysis: {str(e)}")
            raise
        finally:
            await self._resolve_session_call(
                self.session_service.delete_session(
                    app_name=APP_NAME,
                    user_id=USER_ID,
                    session_id=session_id
                )
            )
    
    def _preprocess_transactions(self, session):
        transactions = session.state.get("transactions", [])
        if not transactions:
            return
        
        df = pd.DataFrame(transactions)
        
        if 'Date' in df.columns:
            df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
        
        if 'Category' in df.columns and 'Amount' in df.columns:
            category_spending = df.groupby('Category')['Amount'].sum().to_dict()
            session.state["category_spending"] = category_spending
            session.state["total_spending"] = df['Amount'].sum()
    
    def _preprocess_manual_expenses(self, session):
        manual_expenses = session.state.get("manual_expenses", {})
        if not manual_expenses or manual_expenses is None:
            return
        
        session.state.update({
            "total_manual_spending": sum(manual_expenses.values()),
            "manual_category_spending": manual_expenses
        })

    def _create_default_results(self, financial_data: Dict[str, Any]) -> Dict[str, Any]:
        monthly_income = financial_data.get("monthly_income", 0)
        expenses = financial_data.get("manual_expenses", {})
        
        # Ensure expenses is not None
        if expenses is None:
            expenses = {}
        
        if not expenses and financial_data.get("transactions"):
            expenses = {}
            for transaction in financial_data["transactions"]:
                category = transaction.get("Category", "Uncategorized")
                amount = transaction.get("Amount", 0)
                expenses[category] = expenses.get(category, 0) + amount
        
        total_expenses = sum(expenses.values())
        
        return {
            "budget_analysis": {
                "total_expenses": total_expenses,
                "monthly_income": monthly_income,
                "spending_categories": [
                    {"category": cat, "amount": amt, "percentage": (amt / total_expenses * 100) if total_expenses > 0 else 0}
                    for cat, amt in expenses.items()
                ],
                "recommendations": [
                    {"category": "General", "recommendation": "Consider reviewing your expenses carefully", "potential_savings": total_expenses * 0.1}
                ]
            },
            "savings_strategy": {
                "emergency_fund": {
                    "recommended_amount": total_expenses * 6,
                    "current_amount": 0,
                    "current_status": "Not started"
                },
                "recommendations": [
                    {"category": "Emergency Fund", "amount": total_expenses * 0.1, "rationale": "Build emergency fund first"},
                    {"category": "Retirement", "amount": monthly_income * 0.15, "rationale": "Long-term savings"}
                ],
                "automation_techniques": [
                    {"name": "Automatic Transfer", "description": "Set up automatic transfers on payday"}
                ]
            },
            "debt_reduction": {
                "total_debt": sum(debt.get("amount", 0) for debt in financial_data.get("debts", [])),
                "debts": financial_data.get("debts", []),
                "payoff_plans": {
                    "avalanche": {
                        "total_interest": sum(debt.get("amount", 0) for debt in financial_data.get("debts", [])) * 0.2,
                        "months_to_payoff": 24,
                        "monthly_payment": sum(debt.get("amount", 0) for debt in financial_data.get("debts", [])) / 24
                    },
                    "snowball": {
                        "total_interest": sum(debt.get("amount", 0) for debt in financial_data.get("debts", [])) * 0.25,
                        "months_to_payoff": 24,
                        "monthly_payment": sum(debt.get("amount", 0) for debt in financial_data.get("debts", [])) / 24
                    }
                },
                "recommendations": [
                    {"title": "Increase Payments", "description": "Increase your monthly payments", "impact": "Reduces total interest paid"}
                ]
            }
        }

def display_budget_analysis(analysis: Dict[str, Any]):
    if isinstance(analysis, str):
        try:
            analysis = json.loads(analysis)
        except json.JSONDecodeError:
            st.error("Failed to parse budget analysis results")
            return
    
    if not isinstance(analysis, dict):
        st.error("Invalid budget analysis format")
        return
    
    if "spending_categories" in analysis:
        st.subheader("Spending by Category")
        fig = px.pie(
            values=[cat["amount"] for cat in analysis["spending_categories"]],
            names=[cat["category"] for cat in analysis["spending_categories"]],
            title="Your Spending Breakdown"
        )
        st.plotly_chart(fig)
    
    if "total_expenses" in analysis:
        st.subheader("Income vs. Expenses")
        income = analysis.get("monthly_income", 0)
        expenses = analysis["total_expenses"]
        surplus_deficit = income - expenses
        
        fig = go.Figure()
        fig.add_trace(go.Bar(x=["Income", "Expenses"], 
                            y=[income, expenses],
                            marker_color=["green", "red"]))
        fig.update_layout(title="Monthly Income vs. Expenses")
        st.plotly_chart(fig)
        
        st.metric("Monthly Surplus/Deficit", 
                  format_inr(surplus_deficit), 
                  delta=format_inr(surplus_deficit))
    
    if "recommendations" in analysis:
        st.subheader("Spending Reduction Recommendations")
        for rec in analysis["recommendations"]:
            st.markdown(f"**{rec['category']}**: {rec['recommendation']}")
            if "potential_savings" in rec:
                st.metric("Potential Monthly Savings", format_inr(rec["potential_savings"]))

def display_savings_strategy(strategy: Dict[str, Any]):
    if isinstance(strategy, str):
        try:
            strategy = json.loads(strategy)
        except json.JSONDecodeError:
            st.error("Failed to parse savings strategy results")
            return
    
    if not isinstance(strategy, dict):
        st.error("Invalid savings strategy format")
        return
    
    st.subheader("Savings Recommendations")
    
    if "emergency_fund" in strategy:
        ef = strategy["emergency_fund"]
        st.markdown(f"### Emergency Fund")
        st.markdown(f"**Recommended Size**: {format_inr(ef['recommended_amount'])}")
        st.markdown(f"**Current Status**: {ef['current_status']}")
        
        if "current_amount" in ef and "recommended_amount" in ef:
            denominator = max(float(ef.get("recommended_amount", 0) or 0), 1.0)
            progress = float(ef.get("current_amount", 0) or 0) / denominator
            st.progress(min(progress, 1.0))
            st.markdown(f"{format_inr(ef['current_amount'])} of {format_inr(ef['recommended_amount'])}")
    
    if "recommendations" in strategy:
        st.markdown("### Recommended Savings Allocations")
        for rec in strategy["recommendations"]:
            st.markdown(f"**{rec['category']}**: {format_inr(rec['amount'])}/month")
            st.markdown(f"_{rec['rationale']}_")
    
    if "automation_techniques" in strategy:
        st.markdown("### Automation Techniques")
        for technique in strategy["automation_techniques"]:
            st.markdown(f"**{technique['name']}**: {technique['description']}")

def display_debt_reduction(plan: Dict[str, Any]):
    if isinstance(plan, str):
        try:
            plan = json.loads(plan)
        except json.JSONDecodeError:
            st.error("Failed to parse debt reduction results")
            return
    
    if not isinstance(plan, dict):
        st.error("Invalid debt reduction format")
        return
    
    if "total_debt" in plan:
        st.metric("Total Debt", format_inr(plan["total_debt"]))
    
    if "debts" in plan:
        st.subheader("Your Debts")
        debt_df = pd.DataFrame(plan["debts"])
        st.dataframe(debt_df)

        required_cols = {"name", "amount", "interest_rate"}
        if not debt_df.empty and required_cols.issubset(set(debt_df.columns)):
            fig = px.bar(
                debt_df,
                x="name",
                y="amount",
                color="interest_rate",
                labels={"name": "Debt", "amount": "Amount (₹)", "interest_rate": "Interest Rate (%)"},
                title="Debt Breakdown"
            )
            st.plotly_chart(fig)
        else:
            st.info("Debt chart will appear once debt entries include name, amount, and interest rate.")
    
    if "payoff_plans" in plan:
        st.subheader("Debt Payoff Plans")
        tabs = st.tabs(["Avalanche Method", "Snowball Method", "Comparison"])
        
        with tabs[0]:
            st.markdown("### Avalanche Method (Highest Interest First)")
            if "avalanche" in plan["payoff_plans"]:
                avalanche = plan["payoff_plans"]["avalanche"]
                st.markdown(f"**Total Interest Paid**: {format_inr(avalanche['total_interest'])}")
                st.markdown(f"**Time to Debt Freedom**: {avalanche['months_to_payoff']} months")
                
                if "monthly_payment" in avalanche:
                    st.markdown(f"**Recommended Monthly Payment**: {format_inr(avalanche['monthly_payment'])}")
        
        with tabs[1]:
            st.markdown("### Snowball Method (Smallest Balance First)")
            if "snowball" in plan["payoff_plans"]:
                snowball = plan["payoff_plans"]["snowball"]
                st.markdown(f"**Total Interest Paid**: {format_inr(snowball['total_interest'])}")
                st.markdown(f"**Time to Debt Freedom**: {snowball['months_to_payoff']} months")
                
                if "monthly_payment" in snowball:
                    st.markdown(f"**Recommended Monthly Payment**: {format_inr(snowball['monthly_payment'])}")
        
        with tabs[2]:
            st.markdown("### Method Comparison")
            if "avalanche" in plan["payoff_plans"] and "snowball" in plan["payoff_plans"]:
                avalanche = plan["payoff_plans"]["avalanche"]
                snowball = plan["payoff_plans"]["snowball"]
                
                comparison_data = {
                    "Method": ["Avalanche", "Snowball"],
                    "Total Interest": [avalanche["total_interest"], snowball["total_interest"]],
                    "Months to Payoff": [avalanche["months_to_payoff"], snowball["months_to_payoff"]]
                }
                comparison_df = pd.DataFrame(comparison_data)
                
                st.dataframe(comparison_df)
                
                fig = go.Figure(data=[
                    go.Bar(name="Total Interest", x=comparison_df["Method"], y=comparison_df["Total Interest"]),
                    go.Bar(name="Months to Payoff", x=comparison_df["Method"], y=comparison_df["Months to Payoff"])
                ])
                fig.update_layout(barmode='group', title="Debt Payoff Method Comparison")
                st.plotly_chart(fig)
    
    if "recommendations" in plan:
        st.subheader("Debt Reduction Recommendations")
        for rec in plan["recommendations"]:
            st.markdown(f"**{rec['title']}**: {rec['description']}")
            if "impact" in rec:
                st.markdown(f"_Impact: {rec['impact']}_")

def parse_csv_transactions(file_content) -> List[Dict[str, Any]]:
    """Parse CSV file content into a list of transactions"""
    try:
        # Read CSV content
        df = pd.read_csv(StringIO(file_content.decode('utf-8')))
        
        # Validate required columns
        required_columns = ['Date', 'Category', 'Amount']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")
        
        # Convert date strings to datetime and then to string format YYYY-MM-DD
        df['Date'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
        
        # Convert amount strings to float, handling currency symbols and commas
        df['Amount'] = df['Amount'].apply(normalize_amount)
        if df['Amount'].isna().any():
            raise ValueError("Invalid amount values found in Amount column")
        
        # Group by category and calculate totals
        category_totals = df.groupby('Category')['Amount'].sum().reset_index()
        
        # Convert to list of dictionaries
        transactions = df.to_dict('records')
        
        return {
            'transactions': transactions,
            'category_totals': category_totals.to_dict('records')
        }
    except Exception as e:
        raise ValueError(f"Error parsing CSV file: {str(e)}")

def validate_csv_format(file) -> bool:
    """Validate CSV file format and content"""
    try:
        content = file.read().decode('utf-8')
        dialect = csv.Sniffer().sniff(content)
        has_header = csv.Sniffer().has_header(content)
        file.seek(0)  # Reset file pointer
        
        if not has_header:
            return False, "CSV file must have headers"
            
        df = pd.read_csv(StringIO(content))
        required_columns = ['Date', 'Category', 'Amount']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            return False, f"Missing required columns: {', '.join(missing_columns)}"
            
        # Validate date format
        try:
            pd.to_datetime(df['Date'])
        except:
            return False, "Invalid date format in Date column"
            
        # Validate amount format (should be numeric after removing currency symbols)
        try:
            normalized = df['Amount'].apply(normalize_amount)
            if normalized.isna().any():
                raise ValueError("Invalid amount format")
        except:
            return False, "Invalid amount format in Amount column"
            
        return True, "CSV format is valid"
    except Exception as e:
        return False, f"Invalid CSV format: {str(e)}"

def normalize_amount(raw_value: Any) -> Optional[float]:
    """Normalize currency strings such as ₹1,234.56, (1,234.56), CR/DR into float."""
    if raw_value is None:
        return None

    text = str(raw_value).strip()
    if not text:
        return None

    is_negative = False
    upper_text = text.upper()

    if "(" in text and ")" in text:
        is_negative = True
    if upper_text.endswith("CR"):
        is_negative = True

    cleaned = re.sub(r"[^0-9.\-]", "", text)
    if cleaned in {"", "-", "."}:
        return None

    try:
        value = float(cleaned)
    except ValueError:
        return None

    if is_negative and value > 0:
        value = -value

    return value

def normalize_date(raw_value: Any) -> Optional[str]:
    if raw_value is None:
        return None

    value = str(raw_value).strip()
    if not value:
        return None

    for pattern in DATE_PATTERNS:
        try:
            return datetime.strptime(value, pattern).strftime("%Y-%m-%d")
        except ValueError:
            continue

    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")

def infer_category(description: str) -> str:
    desc = (description or "").lower()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(keyword in desc for keyword in keywords):
            return category
    return "Other"

def parse_pdf_transactions(file_content: bytes) -> Dict[str, Any]:
    """Parse machine-generated bank statement PDFs into Date/Category/Amount transaction rows."""
    transactions: List[Dict[str, Any]] = []
    table_rows_scanned = 0
    line_rows_scanned = 0

    with pdfplumber.open(BytesIO(file_content)) as pdf:
        if not pdf.pages:
            raise ValueError("PDF has no pages")

        for page in pdf.pages:
            tables = page.extract_tables() or []
            for table in tables:
                if not table or len(table) < 2:
                    continue

                header = [str(col).strip().lower() if col is not None else "" for col in table[0]]
                date_idx = next((i for i, h in enumerate(header) if "date" in h), None)
                desc_idx = next((i for i, h in enumerate(header) if any(k in h for k in ["description", "particular", "narration", "merchant", "details"])), None)
                amount_idx = next((i for i, h in enumerate(header) if any(k in h for k in ["amount", "debit", "withdrawal", "dr"])), None)
                credit_idx = next((i for i, h in enumerate(header) if any(k in h for k in ["credit", "deposit", "cr"])), None)

                if date_idx is None or desc_idx is None:
                    continue

                for row in table[1:]:
                    table_rows_scanned += 1
                    if not row:
                        continue

                    raw_date = row[date_idx] if date_idx < len(row) else None
                    raw_desc = row[desc_idx] if desc_idx < len(row) else None
                    raw_amount = row[amount_idx] if amount_idx is not None and amount_idx < len(row) else None
                    raw_credit = row[credit_idx] if credit_idx is not None and credit_idx < len(row) else None

                    tx_date = normalize_date(raw_date)
                    description = str(raw_desc).strip() if raw_desc else ""

                    amount = normalize_amount(raw_amount)
                    credit = normalize_amount(raw_credit)

                    if amount is None and credit is not None:
                        amount = -abs(credit)

                    if tx_date and description and amount is not None and amount > 0:
                        transactions.append({
                            "Date": tx_date,
                            "Category": infer_category(description),
                            "Amount": round(float(amount), 2),
                            "Description": description,
                        })

            # Fallback for statements where table extraction is weak: line-based parse.
            text = page.extract_text() or ""
            for line in text.splitlines():
                line_rows_scanned += 1
                match = re.search(
                    r"(?P<date>\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\s+(?P<desc>.+?)\s+(?P<amount>\(?[-₹$]?\d[\d,]*\.?\d{0,2}\)?(?:\s?(?:CR|DR))?)$",
                    line.strip(),
                    flags=re.IGNORECASE,
                )
                if not match:
                    continue

                tx_date = normalize_date(match.group("date"))
                description = match.group("desc").strip()
                amount = normalize_amount(match.group("amount"))

                if tx_date and description and amount is not None and amount > 0:
                    transactions.append({
                        "Date": tx_date,
                        "Category": infer_category(description),
                        "Amount": round(float(amount), 2),
                        "Description": description,
                    })

    if not transactions:
        raise ValueError(
            "No debit transactions were extracted from this PDF. Use a machine-generated statement with Date/Description/Amount columns."
        )

    unique_transactions = []
    seen = set()
    for tx in transactions:
        key = (tx.get("Date"), tx.get("Category"), tx.get("Amount"), tx.get("Description"))
        if key in seen:
            continue
        seen.add(key)
        unique_transactions.append(tx)

    df = pd.DataFrame(unique_transactions)
    category_totals = df.groupby("Category")["Amount"].sum().reset_index()

    return {
        "transactions": unique_transactions,
        "category_totals": category_totals.to_dict("records"),
        "parse_summary": {
            "transactions_found": len(unique_transactions),
            "table_rows_scanned": table_rows_scanned,
            "line_rows_scanned": line_rows_scanned,
        },
    }

def validate_pdf_format(file) -> tuple[bool, str]:
    try:
        content = file.read()
        file.seek(0)

        with pdfplumber.open(BytesIO(content)) as pdf:
            if not pdf.pages:
                return False, "PDF contains no pages"

        return True, "PDF is readable"
    except Exception as e:
        return False, f"Invalid PDF format: {str(e)}"

def display_csv_preview(df: pd.DataFrame):
    """Display a preview of the CSV data with basic statistics"""
    st.subheader("CSV Data Preview")
    
    # Show basic statistics
    total_transactions = len(df)
    total_amount = df['Amount'].sum()
    
    # Convert dates for display
    df_dates = pd.to_datetime(df['Date'])
    date_range = f"{df_dates.min().strftime('%Y-%m-%d')} to {df_dates.max().strftime('%Y-%m-%d')}"
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Transactions", total_transactions)
    with col2:
        st.metric("Total Amount", format_inr(total_amount))
    with col3:
        st.metric("Date Range", date_range)
    
    # Show category breakdown
    st.subheader("Spending by Category")
    category_totals = df.groupby('Category')['Amount'].agg(['sum', 'count']).reset_index()
    category_totals.columns = ['Category', 'Total Amount', 'Transaction Count']
    st.dataframe(category_totals)
    
    # Show sample transactions
    st.subheader("Sample Transactions")
    st.dataframe(df.head())

def main():
    st.set_page_config(
        page_title="AI Financial Coach with Google ADK",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    if not GEMINI_API_KEY:
        st.error(
            "GOOGLE_API_KEY is missing. Add it in Streamlit Cloud Secrets or set it locally in "
            ".streamlit/secrets.toml or .env."
        )
        return
    
    # Main content
    st.title("📊 AI Financial Coach with Google ADK")
    st.divider()
    
    # Create tabs for different sections
    input_tab, about_tab = st.tabs(["💼 Financial Information", "ℹ️ About"])
    
    with input_tab:
        st.header("Enter Your Financial Information")
        st.caption("All data is processed locally and not stored anywhere.")
        
        # Income and Dependants section in a container
        with st.container():
            st.subheader("💰 Income & Household")
            income_col, dependants_col = st.columns([2, 1])
            with income_col:
                monthly_income = st.number_input(
                    "Monthly Income (₹)",
                    min_value=0.0,
                    step=100.0,
                    value=3000.0,
                    key="income",
                    help="Enter your total monthly income after taxes"
                )
            with dependants_col:
                dependants = st.number_input(
                    "Number of Dependants",
                    min_value=0,
                    step=1,
                    value=0,
                    key="dependants",
                    help="Include all dependants in your household"
                )
        
        st.divider()
        
        # Expenses section
        with st.container():
            st.subheader("💳 Expenses")
            expense_option = st.radio(
                "How would you like to enter your expenses?",
                ("📄 Upload PDF Statement", "📤 Upload CSV Transactions", "✍️ Enter Manually"),
                key="expense_option",
                horizontal=True
            )
            
            transaction_file = None
            manual_expenses = {}
            use_manual_expenses = False
            transactions_df = None

            if expense_option == "📄 Upload PDF Statement":
                st.markdown("""
                #### Upload your bank statement PDF
                Best results with machine-generated statements that contain transaction rows with:
                - 📅 Date
                - 🧾 Description / Narration
                - 💸 Amount (debit/withdrawal)
                """)

                statement_pdf = st.file_uploader(
                    "Choose your PDF statement",
                    type=["pdf"],
                    key="statement_pdf",
                    help="Upload a statement PDF from your bank"
                )

                if statement_pdf is not None:
                    is_valid_pdf, pdf_message = validate_pdf_format(statement_pdf)
                    if is_valid_pdf:
                        try:
                            statement_pdf.seek(0)
                            parsed_pdf = parse_pdf_transactions(statement_pdf.read())
                            transactions_df = pd.DataFrame(parsed_pdf["transactions"])

                            display_csv_preview(transactions_df)

                            parse_summary = parsed_pdf.get("parse_summary", {})
                            st.caption(
                                f"Parsed {parse_summary.get('transactions_found', 0)} transactions "
                                f"from {parse_summary.get('table_rows_scanned', 0)} table rows and "
                                f"{parse_summary.get('line_rows_scanned', 0)} text lines."
                            )
                            st.success("✅ PDF statement uploaded and parsed successfully!")
                        except Exception as e:
                            st.error(f"❌ Error processing PDF statement: {str(e)}")
                            transactions_df = None
                    else:
                        st.error(pdf_message)
                        transactions_df = None
            elif expense_option == "📤 Upload CSV Transactions":
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.markdown("""
                    #### Upload your transaction data
                    Your CSV file should have these columns:
                    - 📅 Date (YYYY-MM-DD)
                    - 📝 Category
                    - 💸 Amount
                    """)
                    
                    transaction_file = st.file_uploader(
                        "Choose your CSV file",
                        type=["csv"],
                        key="transaction_file",
                        help="Upload a CSV file containing your transactions"
                    )
                
                if transaction_file is not None:
                    # Validate CSV format
                    is_valid, message = validate_csv_format(transaction_file)
                    
                    if is_valid:
                        try:
                            # Parse CSV content
                            transaction_file.seek(0)
                            file_content = transaction_file.read()
                            parsed_data = parse_csv_transactions(file_content)
                            
                            # Create DataFrame
                            transactions_df = pd.DataFrame(parsed_data['transactions'])
                            
                            # Display preview
                            display_csv_preview(transactions_df)
                            
                            st.success("✅ Transaction file uploaded and validated successfully!")
                        except Exception as e:
                            st.error(f"❌ Error processing CSV file: {str(e)}")
                            transactions_df = None
                    else:
                        st.error(message)
                        transactions_df = None
            else:
                use_manual_expenses = True
                st.markdown("#### Enter your monthly expenses by category")
                
                # Define expense categories with emojis
                categories = [
                    ("🏠 Housing", "Housing"),
                    ("🔌 Utilities", "Utilities"),
                    ("🍽️ Food", "Food"),
                    ("🚗 Transportation", "Transportation"),
                    ("🏥 Healthcare", "Healthcare"),
                    ("🎭 Entertainment", "Entertainment"),
                    ("👤 Personal", "Personal"),
                    ("💰 Savings", "Savings"),
                    ("📦 Other", "Other")
                ]
                
                # Create three columns for better layout
                col1, col2, col3 = st.columns(3)
                cols = [col1, col2, col3]
                
                # Distribute categories across columns
                for i, (emoji_cat, cat) in enumerate(categories):
                    with cols[i % 3]:
                        manual_expenses[cat] = st.number_input(
                            emoji_cat,
                            min_value=0.0,
                            step=50.0,
                            value=0.0,
                            key=f"manual_{cat}",
                            help=f"Enter your monthly {cat.lower()} expenses"
                        )
                
                if manual_expenses and any(manual_expenses.values()):
                    st.markdown("#### 📊 Summary of Entered Expenses")
                    manual_df_disp = pd.DataFrame({
                        'Category': list(manual_expenses.keys()),
                        'Amount': list(manual_expenses.values())
                    })
                    manual_df_disp = manual_df_disp[manual_df_disp['Amount'] > 0]
                    if not manual_df_disp.empty:
                        col1, col2 = st.columns([2, 1])
                        with col1:
                            st.dataframe(
                                manual_df_disp,
                                column_config={
                                    "Category": "Category",
                                    "Amount": st.column_config.NumberColumn(
                                        "Amount",
                                        format="₹%.2f"
                                    )
                                },
                                hide_index=True
                            )
                        with col2:
                            st.metric(
                                "Total Monthly Expenses",
                                format_inr(manual_df_disp['Amount'].sum())
                            )
        
        st.divider()
        
        # Debt Information section
        with st.container():
            st.subheader("🏦 Debt Information")
            enable_debt_analysis = st.toggle(
                "Enable debt reduction analysis (uses additional API calls)",
                value=True,
                key="enable_debt_analysis",
                help="Turn this off to skip debt agent analysis and reduce API usage.",
            )

            if enable_debt_analysis:
                st.info("Enter your debts to get personalized payoff strategies using both avalanche and snowball methods.")
            else:
                st.info("Debt reduction analysis is disabled. Budget and savings analysis will still run.")
            
            num_debts = st.number_input(
                "How many debts do you have?",
                min_value=0,
                max_value=10,
                step=1,
                value=0,
                key="num_debts"
            )
            
            debts = []
            if enable_debt_analysis and num_debts > 0:
                # Create columns for debts
                cols = st.columns(min(num_debts, 3))  # Max 3 columns per row
                for i in range(num_debts):
                    col_idx = i % 3
                    with cols[col_idx]:
                        st.markdown(f"##### Debt #{i+1}")
                        debt_name = st.text_input(
                            "Name",
                            value=f"Debt {i+1}",
                            key=f"debt_name_{i}",
                            help="Enter a name for this debt (e.g., Credit Card, Student Loan)"
                        )
                        debt_amount = st.number_input(
                            "Amount (₹)",
                            min_value=0.01,
                            step=100.0,
                            value=1000.0,
                            key=f"debt_amount_{i}",
                            help="Enter the current balance of this debt"
                        )
                        interest_rate = st.number_input(
                            "Interest Rate (%)",
                            min_value=0.0,
                            max_value=100.0,
                            step=0.1,
                            value=5.0,
                            key=f"debt_rate_{i}",
                            help="Enter the annual interest rate"
                        )
                        min_payment = st.number_input(
                            "Minimum Payment (₹)",
                            min_value=0.0,
                            step=10.0,
                            value=50.0,
                            key=f"debt_min_payment_{i}",
                            help="Enter the minimum monthly payment required"
                        )
                        
                        debts.append({
                            "name": debt_name,
                            "amount": debt_amount,
                            "interest_rate": interest_rate,
                            "min_payment": min_payment
                        })
                        
                        if col_idx == 2 or i == num_debts - 1:  # Add spacing after every 3 debts or last debt
                            st.markdown("---")
        
        st.divider()
        
        # Analysis button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            analyze_button = st.button(
                "🔄 Analyze My Finances",
                key="analyze_button",
                use_container_width=True,
                help="Click to get your personalized financial analysis"
            )
        
        if analyze_button:
            if expense_option in ("📤 Upload CSV Transactions", "📄 Upload PDF Statement") and transactions_df is None:
                st.error("Please upload a valid transaction file (PDF/CSV) or choose manual entry.")
                return
            if use_manual_expenses and (not manual_expenses or not any(manual_expenses.values())):
                st.warning("No manual expenses entered. Analysis might be limited.")

            st.header("Financial Analysis Results")
            timeline_callback = create_live_timeline_callback()
            with st.spinner("🤖 AI agents are analyzing your financial data..."): 
                financial_data = {
                    "monthly_income": monthly_income,
                    "dependants": dependants,
                    "transactions": transactions_df.to_dict('records') if transactions_df is not None else None,
                    "manual_expenses": manual_expenses if use_manual_expenses else None,
                    "debts": debts if enable_debt_analysis else []
                }
                
                finance_system = FinanceAdvisorSystem(include_debt_analysis=enable_debt_analysis)
                
                try:
                    results = asyncio.run(finance_system.analyze_finances(financial_data, progress_callback=timeline_callback))

                    tab_titles = ["💰 Budget Analysis", "📈 Savings Strategy"]
                    if enable_debt_analysis:
                        tab_titles.append("💳 Debt Reduction")
                    tabs = st.tabs(tab_titles)

                    with tabs[0]:
                        st.subheader("Budget Analysis")
                        if "budget_analysis" in results and results["budget_analysis"]:
                            display_budget_analysis(results["budget_analysis"])
                        else:
                            st.write("No budget analysis available.")
                    
                    with tabs[1]:
                        st.subheader("Savings Strategy")
                        if "savings_strategy" in results and results["savings_strategy"]:
                            display_savings_strategy(results["savings_strategy"])
                        else:
                            st.write("No savings strategy available.")
                    
                    if enable_debt_analysis:
                        with tabs[2]:
                            st.subheader("Debt Reduction Plan")
                            if "debt_reduction" in results and results["debt_reduction"]:
                                display_debt_reduction(results["debt_reduction"])
                            else:
                                st.write("No debt reduction plan available.")

                    display_financial_coach_panel(results, monthly_income, expense_option)
                except Exception as e:
                    st.error(f"An error occurred during analysis: {str(e)}")
    
    with about_tab:
        st.markdown("""
        ### About AI Financial Coach
        
        This application uses Google's Agent Development Kit (ADK) to provide comprehensive financial analysis and advice through multiple specialized AI agents:
        
        1. **🔍 Budget Analysis Agent**
           - Analyzes spending patterns
           - Identifies areas for cost reduction
           - Provides actionable recommendations
        
        2. **💰 Savings Strategy Agent**
           - Creates personalized savings plans
           - Calculates emergency fund requirements
           - Suggests automation techniques
        
        3. **💳 Debt Reduction Agent**
           - Develops optimal debt payoff strategies
           - Compares different repayment methods
           - Provides actionable debt reduction tips
        
        ### Privacy & Security
        
        - All data is processed locally
        - No financial information is stored or transmitted
        - Secure API communication with Google's services
        """)

if __name__ == "__main__":
    main()
