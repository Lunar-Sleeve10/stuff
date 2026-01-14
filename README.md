import sqlite3
import json
import re
import os
import logging
import sys
from typing import TypedDict, List, Dict, Any, Optional, Tuple
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
from threading import Lock
from abc import ABC, abstractmethod
from enum import Enum
import time  
import litellm
from langgraph.graph import StateGraph, END

import gradio as gr
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

try:
    import sqlparse
    SQLPARSE_AVAILABLE = True
except ImportError:
    SQLPARSE_AVAILABLE = False
    logging.warning("sqlparse not available")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ExecutionMode(Enum):
    DIRECT_SQL = "direct_sql"
    LIGHT_PLAN = "light_plan"
    FULL_PLAN = "full_plan"


@dataclass
class DatabaseConfig:
    db_type: str
    connection_string: str
    max_rows: int = 1000
    timeout: int = 30
    read_only: bool = True


@dataclass
class SystemConfig:
    llm_provider: str
    api_key: str
    model_name: str
    ollama_sql_model: str = "sqlcoder:7b-q5_1"
    judge_model: str = "groq/llama-3.1-8b-instant"
    temperature: float = 0.1
    max_clarifications: int = 3
    max_rows: int = 1000
    data_dictionary: Optional[Dict] = None


class DatabaseAdapter(ABC):
    @abstractmethod
    def get_tables(self) -> List[str]:
        pass
    
    @abstractmethod
    def get_columns(self, table_name: str) -> List[str]:
        pass
    
    @abstractmethod
    def execute_query(self, query: str, limit: int) -> Tuple[List[Any], List[str]]:
        pass
    
    @abstractmethod
    def get_schema_info(self, tables: List[str]) -> str:
        pass
    
    @abstractmethod
    def get_full_schema(self) -> str:
        pass
    
    @abstractmethod
    def close(self):
        pass


class SQLiteAdapter(DatabaseAdapter):
    def __init__(self, config: DatabaseConfig):
        self.config = config
        self.conn = None
        self._lock = Lock()
        self._connect()
    
    def _connect(self):
        try:
            mode = "ro" if self.config.read_only else "rwc"
            self.conn = sqlite3.connect(
                f"file:{self.config.connection_string}?mode={mode}",
                uri=True,
                timeout=self.config.timeout,
                check_same_thread=False
            )
            logger.info(f"Connected to SQLite: {self.config.connection_string}")
        except Exception as e:
            logger.error(f"SQLite connection failed: {e}")
            raise
    
    def get_tables(self) -> List[str]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            return [row[0] for row in cursor.fetchall()]
    
    def get_columns(self, table_name: str) -> List[str]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(f"PRAGMA table_info({self._sanitize(table_name)});")
            return [row[1] for row in cursor.fetchall()]
    
    def execute_query(self, query: str, limit: int) -> Tuple[List[Any], List[str]]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(query)
            results = cursor.fetchmany(limit)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            return results, columns
    
    def get_schema_info(self, tables: List[str]) -> str:
        schema_parts = []
        with self._lock:
            cursor = self.conn.cursor()
            for table in tables:
                safe_table = self._sanitize(table)
                cursor.execute(f"PRAGMA table_info({safe_table});")
                columns = cursor.fetchall()
                col_info = [f"{col[1]} {col[2]}" for col in columns]
                schema_parts.append(f"{table}({', '.join(col_info)})")
        return "\n".join(schema_parts)
    
    def get_full_schema(self) -> str:
        """Get complete database schema"""
        tables = self.get_tables()
        return self.get_schema_info(tables)
    
    def _sanitize(self, name: str) -> str:
        if not re.match(r'^[a-zA-Z0-9_]+$', name):
            raise ValueError(f"Invalid identifier: {name}")
        return name
    
    def close(self):
        if self.conn:
            self.conn.close()


class GenericDatabaseAdapter(DatabaseAdapter):
    """Generic adapter for any database with connection string"""
    def __init__(self, config: DatabaseConfig):
        self.config = config
        self.conn = None
        self._lock = Lock()
        self._connect()
    
    def _connect(self):
        logger.warning(f"Using SQLite fallback for db_type: {self.config.db_type}")
        mode = "ro" if self.config.read_only else "rwc"
        self.conn = sqlite3.connect(
            f"file:{self.config.connection_string}?mode={mode}",
            uri=True,
            timeout=self.config.timeout,
            check_same_thread=False
        )
    
    def get_tables(self) -> List[str]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            return [row[0] for row in cursor.fetchall()]
    
    def get_columns(self, table_name: str) -> List[str]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(f"PRAGMA table_info({table_name});")
            return [row[1] for row in cursor.fetchall()]
    
    def execute_query(self, query: str, limit: int) -> Tuple[List[Any], List[str]]:
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute(query)
            results = cursor.fetchmany(limit)
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            return results, columns
    
    def get_schema_info(self, tables: List[str]) -> str:
        schema_parts = []
        with self._lock:
            cursor = self.conn.cursor()
            for table in tables:
                cursor.execute(f"PRAGMA table_info({table});")
                columns = cursor.fetchall()
                col_info = [f"{col[1]} {col[2]}" for col in columns]
                schema_parts.append(f"{table}({', '.join(col_info)})")
        return "\n".join(schema_parts)
    
    def get_full_schema(self) -> str:
        tables = self.get_tables()
        return self.get_schema_info(tables)
    
    def close(self):
        if self.conn:
            self.conn.close()


class SchemaCache:
    """Cache for database schema to avoid repeated queries"""
    _cache = {}
    _lock = Lock()
    
    @classmethod
    def get_schema(cls, db_path: str, adapter: DatabaseAdapter) -> str:
        with cls._lock:
            if db_path not in cls._cache:
                logger.info(f"Building schema cache for: {db_path}")
                cls._cache[db_path] = adapter.get_full_schema()
                logger.info(f"Schema cached: {len(cls._cache[db_path])} chars")
            return cls._cache[db_path]
    
    @classmethod
    def clear(cls):
        with cls._lock:
            cls._cache.clear()


class LLMResponseParser:
    @staticmethod
    def extract_json(response_text: str) -> Optional[Dict]:
        if not response_text or not isinstance(response_text, str):
            return None
            
        response_text = re.sub(r'```json\s*|\s*```', '', response_text).strip()
        json_match = re.search(r'\{(?:[^{}]|\{[^{}]*\})*\}', response_text, re.DOTALL)
        
        if not json_match:
            return None
        
        try:
            return json.loads(json_match.group())
        except:
            return None
    
    @staticmethod
    def extract_sql(response_text: str) -> str:
        if not response_text:
            return "SELECT 'Error' AS error;"
            
        code_block_pattern = r'```(?:sql)?\s*(.*?)```'
        match = re.search(code_block_pattern, response_text, re.IGNORECASE | re.DOTALL)
        
        if match:
            sql = match.group(1).strip()
            if len(sql) > 10:
                return sql.rstrip(';') + ';'
        
        select_pattern = r'((?:WITH|SELECT)\s+.*?;)'
        match = re.search(select_pattern, response_text, re.IGNORECASE | re.DOTALL)
        
        if match:
            return match.group(1).strip()
        
        return "SELECT 'No valid SQL found' AS error;"


class SQLValidator:
    FORBIDDEN = ['INSERT', 'UPDATE', 'DELETE', 'DROP', 'ALTER', 'TRUNCATE', 'ATTACH', 'DETACH']
    
    @classmethod
    def validate(cls, sql: str) -> Tuple[bool, str]:
        if not sql or not sql.strip():
            return False, "Empty query"
        
        sql_upper = sql.upper()
        sql_clean = re.sub(r"'[^']*'|\"[^\"]*\"", "", sql_upper)
        
        for keyword in cls.FORBIDDEN:
            if re.search(rf'\b{keyword}\b', sql_clean):
                return False, f"Forbidden: {keyword}"
        
        if not re.search(r'\bSELECT\b', sql_clean):
            return False, "Must contain SELECT"
        
        return True, ""


class AgentState(TypedDict):
    question: str
    is_clear: bool
    clarification_message: str
    clarification_count: int
    normalized_question: str
    subtasks: List[str]
    complexity: str
    execution_mode: str
    db_adapter: Optional[DatabaseAdapter]
    full_schema_cache: str
    relevant_tables: List[str]
    relevant_columns: Dict[str, List[str]]
    refined_schema_str: str
    analytical_plan: Dict[str, Any]
    sql_query: str
    sql_generation_metadata: Dict[str, Any]  # Keep this for tracking
    query_result: Dict[str, Any]
    needs_visualization: bool
    visualization_params: Dict[str, Any]
    chart: Optional[go.Figure]
    error: str
    metadata: Dict[str, Any]
    system_config: Optional[SystemConfig]
    verification_passed: bool

def call_llm(config: SystemConfig, prompt: str, model_override: str = None) -> Optional[str]:
    try:
        model = model_override or config.model_name
        model_l = model.lower()

        use_ollama = any(k in model_l for k in ["sqlcoder", "qwen", "coder", "deepseek"])

        logger.info(
            f"LLM routing → model={model}, provider={'ollama' if use_ollama else 'default'}"
        )

        if use_ollama:
            response = litellm.completion(
                model=model,                    # e.g. qwen2.5-coder:7b
                custom_llm_provider="ollama"
,              # ✅ REQUIRED
                api_base="http://localhost:11434",
                messages=[{"role": "user", "content": prompt}],
                temperature=config.temperature,
            )
        else:
            response = litellm.completion(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                api_key=config.api_key,
                temperature=config.temperature,
            )

        return response.choices[0].message.content

    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        return None

def intent_analyzer_node(state: AgentState) -> AgentState:
    """Compact intent validation with SQL analytics domain knowledge"""
    start_time = datetime.now()
    
    question = state['question']
    config = state['system_config']
    clarification_count = state.get('clarification_count', 0)
    
    # Initialize metadata if not present
    if 'metadata' not in state or state['metadata'] is None:
        state['metadata'] = {}
    
    if clarification_count >= config.max_clarifications:
        state['is_clear'] = False
        state['clarification_message'] = f"Max clarifications reached ({config.max_clarifications})"
        return state
    
    # COMPACT prompt - reduced from ~2000 to ~500 tokens
    prompt = f"""Analyze if this is a clear SQL query.

Question: "{question}"

CLEAR patterns: ranking (top/bottom N), share/percentage, comparison (vs/YoY), aggregation (sum/avg/count), distribution (by X), trend (over time), filter (where/only).

Examples CLEAR:
- "top 10 customers by revenue" ✓
- "market share by category" ✓
- "compare Q1 vs Q2" ✓
- "total sales by region" ✓
- "share of NBFC in loan disbursement" ✓

Examples UNCLEAR:
- "show data" ✗ (what data?)
- "sales" ✗ (missing dimension)
- "hello" ✗ (not a query)

Return JSON:
{{"is_clear": true/false, "clarification_message": "ask what OR empty", "detected_pattern": "ranking|share|comparison|aggregation|distribution|trend|filter|unclear"}}

CLEAR = has metric + dimension. UNCLEAR = vague/greeting/missing info."""

    try:
        response = call_llm(config, prompt)
        result = LLMResponseParser.extract_json(response)
        
        if result:
            state['is_clear'] = result.get('is_clear', False)
            state['clarification_message'] = result.get('clarification_message', '')
            detected_pattern = result.get('detected_pattern', 'unknown')
            
            logger.info(f"Intent: pattern='{detected_pattern}', clear={state['is_clear']}")
            
            state['metadata']['query_pattern'] = detected_pattern
            
            if not state['is_clear']:
                state['clarification_count'] = clarification_count + 1
                if not state['clarification_message']:
                    state['clarification_message'] = "Please specify the metric and dimension to analyze."
        else:
            logger.warning("Could not parse intent analysis")
            state['is_clear'] = False
            state['clarification_message'] = "Please rephrase with more specific details."
            state['clarification_count'] = clarification_count + 1
            state['metadata']['query_pattern'] = 'parse_error'
            
    except Exception as e:
        logger.error(f"Intent analysis failed: {e}")
        state['is_clear'] = False
        state['clarification_message'] = "Please provide more details about what you'd like to analyze."
        state['clarification_count'] = clarification_count + 1
        state['metadata']['query_pattern'] = 'error'
    
    state['metadata']['intent_time'] = (datetime.now() - start_time).total_seconds()
    
    if state['is_clear']:
        logger.info(f"✓ CLEAR: '{question}'")
    else:
        logger.info(f"✗ UNCLEAR: '{state['clarification_message']}'")
    
    return state

def table_selector_node(state: AgentState) -> AgentState:
    """Select relevant tables dynamically - works on ANY database"""
    start_time = datetime.now()
    
    question = state['normalized_question']
    subtasks = state['subtasks']
    config = state['system_config']
    full_schema = state['full_schema_cache']
    adapter = state['db_adapter']
    
    # Initialize metadata if not present
    if 'metadata' not in state or state['metadata'] is None:
        state['metadata'] = {}
    
    dd_context = ""
    if config.data_dictionary:
        dd_context = f"\n\nData Dictionary:\n{json.dumps(config.data_dictionary, indent=2)}"
    
    subtasks_str = "\n".join([f"- {task}" for task in subtasks])
    
    # Get all available tables
    all_db_tables = adapter.get_tables()
    logger.info(f"Available tables: {all_db_tables}")
    
    # Build table summary for quick scanning
    table_summary = "\n".join([f"- {table}" for table in all_db_tables])
    
    # ENHANCED: Explicit prompt with step-by-step reasoning
    prompt = f"""You are a database expert analyzing a schema to answer a question.

Question: {question}

Subtasks:
{subtasks_str}

AVAILABLE TABLES:
{table_summary}

FULL SCHEMA (table definitions):
{full_schema}
{dd_context}

ANALYSIS STEPS:
1. Extract KEY ENTITIES from question (nouns: customer, product, loan, sale, employee, etc.)
2. Find tables whose NAMES match these entities
3. If no name match, find tables whose COLUMNS match these entities
4. Select 1-5 most relevant tables

EXAMPLES:
Q: "total sales by customer" → entities: sales, customer → select: invoices, customers, sales
Q: "employee count by department" → entities: employee, department → select: employees, departments
Q: "top products by revenue" → entities: product, revenue → select: products, invoice_items, invoices
Q: "share of NBFC in loans" → entities: nbfc, loan → select: loan, nbfc (or any table with these in name/columns)

Return JSON:
{{
    "relevant_tables": ["table1", "table2"],
    "reasoning": "Found entities 'X, Y' in table names/columns"
}}

CRITICAL:
- ONLY use table names from "AVAILABLE TABLES" list above
- NEVER return empty list [] (always return best guess)
- Prefer table NAME matches over column matches"""

    try:
        response = call_llm(config, prompt)
        result = LLMResponseParser.extract_json(response)
        
        if result and 'relevant_tables' in result and result['relevant_tables']:
            selected_tables = result['relevant_tables']
            logger.info(f"LLM selected tables: {selected_tables}")
            reasoning = result.get('reasoning', 'N/A')
            logger.info(f"LLM reasoning: {reasoning}")
            
            # Verify tables exist
            state['relevant_tables'] = []
            state['relevant_columns'] = {}
            
            for table in selected_tables:
                if table in all_db_tables:
                    try:
                        actual_cols = adapter.get_columns(table)
                        state['relevant_tables'].append(table)
                        state['relevant_columns'][table] = actual_cols
                        logger.info(f"✓ Table '{table}': {len(actual_cols)} columns")
                    except Exception as e:
                        logger.warning(f"✗ Failed to get columns for '{table}': {e}")
                else:
                    logger.warning(f"✗ Table '{table}' not in DB. Available: {all_db_tables}")
            
            if not state['relevant_tables']:
                logger.error("No valid tables after verification - LLM hallucinated")
                raise ValueError("LLM selected non-existent tables")
            
            # STEP 3: Select relevant columns
            columns_available = {}
            for table in state['relevant_tables']:
                columns_available[table] = state['relevant_columns'][table]
            
            col_prompt = f"""Select columns needed for this query.

Question: {question}
Subtasks: {subtasks_str}

EXACT columns available:
{json.dumps(columns_available, indent=2)}

Return JSON:
{{"relevant_columns": {{"table1": ["col1", "col2"]}}, "reasoning": "why"}}

Use EXACT column names (case-sensitive). Don't invent columns."""
            
            col_response = call_llm(config, col_prompt)
            col_result = LLMResponseParser.extract_json(col_response)
            
            if col_result and 'relevant_columns' in col_result:
                verified_cols = {}
                
                for table, cols in col_result['relevant_columns'].items():
                    if table in state['relevant_columns']:
                        actual_table_cols = state['relevant_columns'][table]
                        verified = [c for c in cols if c in actual_table_cols]
                        invalid = [c for c in cols if c not in actual_table_cols]
                        
                        if invalid:
                            logger.warning(f"Table '{table}': Invalid columns {invalid}")
                        
                        if verified:
                            verified_cols[table] = verified
                            logger.info(f"✓ Table '{table}': {len(verified)} columns verified")
                        else:
                            logger.warning(f"No valid columns for '{table}', using all")
                            verified_cols[table] = actual_table_cols
                
                if verified_cols:
                    state['relevant_columns'] = verified_cols
                else:
                    logger.warning("No columns verified, keeping all")
            else:
                logger.warning("No column selection, using all columns")
                
        else:
            logger.error(f"LLM returned empty or invalid: {result}")
            raise ValueError("LLM returned empty table list")
            
    except Exception as e:
        logger.error(f"Table selection failed: {e}")
        logger.warning("Using semantic fallback...")
        
        # SEMANTIC FALLBACK
        state['relevant_tables'] = []
        state['relevant_columns'] = {}
        
        # Extract keywords from question (min 3 chars, alphabetic only)
        question_words = set(re.findall(r'\b[a-zA-Z]{3,}\b', question.lower()))
        logger.info(f"Question keywords: {question_words}")
        
        # Score each table
        table_scores = {}
        
        for table in all_db_tables:
            score = 0
            table_lower = table.lower()
            
            # Check table name matches
            for word in question_words:
                # Exact match or substring match
                if word == table_lower or word in table_lower or table_lower in word:
                    score += 10
                    logger.debug(f"Table '{table}': name match '{word}' (+10)")
            
            # Check column matches
            try:
                columns = adapter.get_columns(table)
                for col in columns:
                    col_lower = col.lower()
                    for word in question_words:
                        # Exact match or substring match
                        if word == col_lower or word in col_lower or col_lower in word:
                            score += 2
                            logger.debug(f"Table '{table}': col '{col}' matches '{word}' (+2)")
            except Exception as col_err:
                logger.warning(f"Could not get columns for '{table}': {col_err}")
                continue
            
            if score > 0:
                table_scores[table] = score
        
        # Select top 3 scoring tables
        if table_scores:
            sorted_tables = sorted(table_scores.items(), key=lambda x: x[1], reverse=True)
            selected = [t[0] for t in sorted_tables[:3]]
            logger.info(f"Semantic scores: {dict(sorted_tables[:5])}")
            logger.info(f"Selected by semantic match: {selected}")
        else:
            # Last resort: first 3 tables
            selected = all_db_tables[:3] if len(all_db_tables) >= 3 else all_db_tables
            logger.warning(f"No semantic matches, using first tables: {selected}")
        
        state['relevant_tables'] = selected
        state['relevant_columns'] = {}
        
        for table in state['relevant_tables']:
            try:
                cols = adapter.get_columns(table)
                state['relevant_columns'][table] = cols
                logger.info(f"Fallback: '{table}' with {len(cols)} columns")
            except Exception as e2:
                logger.error(f"Fallback column fetch failed for '{table}': {e2}")
                # Don't add table if we can't get columns
                state['relevant_columns'][table] = []
    
    # Final validation
    if not state['relevant_tables']:
        state['error'] = "Could not select any valid tables from database"
        logger.error("❌ No tables selected after all attempts")
    else:
        logger.info(f"✅ Final tables: {state['relevant_tables']}")
        for table in state['relevant_tables']:
            cols = state['relevant_columns'].get(table, [])
            logger.info(f"   - {table}: {len(cols)} columns")
    
    # Store timing (numeric value only)
    state['metadata']['table_select_time'] = (datetime.now() - start_time).total_seconds()
    
    return state

def verification_node(state: AgentState) -> AgentState:
    """Verify that selected tables and columns exist in the database"""
    start_time = datetime.now()
    
    adapter = state['db_adapter']
    selected_tables = state['relevant_tables']
    selected_columns = state['relevant_columns']
    
    logger.info("=== Starting Verification ===")
    logger.info(f"Tables to verify: {selected_tables}")
    logger.info(f"Columns to verify: {selected_columns}")
    
    # Get ground truth from database
    actual_tables = adapter.get_tables()
    logger.info(f"Actual tables in DB: {actual_tables}")
    
    valid_tables = []
    valid_columns = {}
    issues = []
    
    for table in selected_tables:
        if table in actual_tables:
            valid_tables.append(table)
            logger.info(f"✓ Table '{table}' exists in database")
            
            # Verify columns for this table
            if table in selected_columns:
                actual_cols = adapter.get_columns(table)
                logger.info(f"  Actual columns in '{table}': {actual_cols}")
                logger.info(f"  Selected columns for '{table}': {selected_columns[table]}")
                
                valid_cols = [col for col in selected_columns[table] if col in actual_cols]
                invalid_cols = [col for col in selected_columns[table] if col not in actual_cols]
                
                if invalid_cols:
                    issues.append(f"Table '{table}': Invalid columns {invalid_cols}")
                    logger.warning(f"✗ Table '{table}': Found invalid columns {invalid_cols}")
                
                if valid_cols:
                    valid_columns[table] = valid_cols
                    logger.info(f"✓ Table '{table}': {len(valid_cols)} valid columns")
                else:
                    # No valid columns selected, use all columns
                    valid_columns[table] = actual_cols
                    issues.append(f"Table '{table}': No valid columns selected, using all {len(actual_cols)} columns")
                    logger.warning(f"⚠ Table '{table}': No valid columns, defaulting to all columns")
            else:
                # No columns specified, use all columns
                actual_cols = adapter.get_columns(table)
                valid_columns[table] = actual_cols
                logger.info(f"✓ Table '{table}': Using all {len(actual_cols)} columns (none specified)")
        else:
            issues.append(f"Table '{table}' does not exist in database")
            logger.error(f"✗ Table '{table}' not found in database")
    
    # Determine if verification passed
    if not valid_tables:
        state['verification_passed'] = False
        state['error'] = "No valid tables found in database. " + "; ".join(issues)
        logger.error("❌ Verification FAILED: No valid tables")
    else:
        state['verification_passed'] = True
        state['relevant_tables'] = valid_tables
        state['relevant_columns'] = valid_columns
        
        if issues:
            logger.warning(f"⚠ Verification passed with issues: {issues}")
        else:
            logger.info("✅ Verification PASSED: All tables and columns valid")
        
        logger.info(f"Final valid tables: {valid_tables}")
        logger.info(f"Final valid columns: {valid_columns}")
    
    state['metadata']['verification_time'] = (datetime.now() - start_time).total_seconds()
    return state


def normalizer_reasoning_node(state: AgentState) -> AgentState:
    """Normalize + Break into subtasks + Determine complexity"""
    start_time = datetime.now()
    
    question = state['question']
    config = state['system_config']
    
    prompt = f"""Analyze the question and break it down.

Question: {question}

Return JSON:
{{
    "normalized_question": "clear rephrased query",
    "subtasks": ["subtask 1", "subtask 2", "subtask 3"],
    "complexity": "simple|medium|complex"
}}

IMPORTANT: 
- subtasks are NOT SQL subqueries
- subtasks are logical steps to answer the question
- Example: "Compare sales by region" -> ["Get sales data by region", "Calculate totals per region", "Compare regions"]

Complexity rules:
- simple: Basic lookup/filter/count (1-2 subtasks)
- medium: Aggregation/grouping/joins (2-3 subtasks)
- complex: Multiple operations/window functions (3+ subtasks)"""

    try:
        response = call_llm(config, prompt)
        result = LLMResponseParser.extract_json(response)
        
        if result:
            state['normalized_question'] = result.get('normalized_question', question)
            state['subtasks'] = result.get('subtasks', [question])
            state['complexity'] = result.get('complexity', 'medium')
        else:
            state['normalized_question'] = question
            state['subtasks'] = [question]
            state['complexity'] = 'medium'
        
        if state['complexity'] == 'simple':
            state['execution_mode'] = ExecutionMode.DIRECT_SQL.value
        elif state['complexity'] == 'medium':
            state['execution_mode'] = ExecutionMode.LIGHT_PLAN.value
        else:
            state['execution_mode'] = ExecutionMode.FULL_PLAN.value
        
        logger.info(f"Subtasks: {state['subtasks']}")
            
    except Exception as e:
        logger.error(f"Normalization failed: {e}")
        state['normalized_question'] = question
        state['subtasks'] = [question]
        state['complexity'] = 'medium'
        state['execution_mode'] = ExecutionMode.LIGHT_PLAN.value
    
    state['metadata']['normalize_time'] = (datetime.now() - start_time).total_seconds()
    return state


def refiner_node(state: AgentState) -> AgentState:
    """Build refined schema from verified tables with explicit column info"""
    adapter = state['db_adapter']
    
    logger.info("=== Building Refined Schema ===")
    
    # CRITICAL: Re-fetch columns from database to ensure accuracy
    # Don't trust the state completely, verify against DB
    for table in state['relevant_tables']:
        try:
            db_columns = adapter.get_columns(table)
            
            # If state has columns for this table, verify they exist
            if table in state['relevant_columns']:
                state_cols = state['relevant_columns'][table]
                verified = [col for col in state_cols if col in db_columns]
                
                if not verified:
                    logger.warning(f"Table '{table}': No valid columns in state, using all DB columns")
                    state['relevant_columns'][table] = db_columns
                elif len(verified) != len(state_cols):
                    logger.warning(f"Table '{table}': Some columns invalid, keeping only {len(verified)}")
                    state['relevant_columns'][table] = verified
            else:
                # No columns in state, use all from DB
                logger.info(f"Table '{table}': No columns in state, using all {len(db_columns)} from DB")
                state['relevant_columns'][table] = db_columns
        except Exception as e:
            logger.error(f"Failed to get columns for '{table}': {e}")
    
    # Get base schema (table definitions with data types)
    base_schema = adapter.get_schema_info(state['relevant_tables'])
    
    # Build enhanced schema with MAXIMUM clarity
    enhanced_schema = "=== DATABASE SCHEMA ===\n\n"
    enhanced_schema += base_schema
    enhanced_schema += "\n\n=== ⚠️ CRITICAL: EXACT COLUMN NAMES ⚠️ ===\n"
    enhanced_schema += "You MUST use these column names EXACTLY as shown below.\n"
    enhanced_schema += "DO NOT change casing, DO NOT guess, DO NOT invent column names.\n\n"
    
    total_columns = 0
    for table in state['relevant_tables']:
        cols = state['relevant_columns'].get(table, [])
        
        if cols:
            enhanced_schema += f"📋 Table: {table}\n"
            enhanced_schema += f"   Columns ({len(cols)}):\n"
            for col in cols:
                enhanced_schema += f"   ✓ {col}\n"
            enhanced_schema += "\n"
            total_columns += len(cols)
        else:
            logger.warning(f"Table '{table}' has no columns in refined schema!")
    
    state['refined_schema_str'] = enhanced_schema
    
    logger.info(f"Enhanced schema built: {len(state['refined_schema_str'])} chars")
    logger.info(f"Tables: {state['relevant_tables']}")
    logger.info(f"Total columns: {total_columns}")
    
    for table in state['relevant_tables']:
        cols = state['relevant_columns'].get(table, [])
        logger.info(f"  {table}: {len(cols)} columns")
        if cols:
            logger.debug(f"    → {cols}")
    
    return state







def planner_node(state: AgentState) -> AgentState:
    """Create analytical plan using subtasks"""
    start_time = datetime.now()
    
    if state['execution_mode'] == ExecutionMode.DIRECT_SQL.value:
        state['analytical_plan'] = {
            'description': 'Direct query',
            'subtasks': state['subtasks']
        }
        return state
    
    config = state['system_config']
    subtasks_str = "\n".join([f"{i+1}. {task}" for i, task in enumerate(state['subtasks'])])
    
    prompt = f"""Create a detailed query plan.

Schema: {state['refined_schema_str']}
Question: {state['normalized_question']}

Subtasks to accomplish:
{subtasks_str}

Return JSON:
{{
    "description": "overall approach",
    "operations": ["specific SQL operation 1", "operation 2"],
    "join_strategy": "how tables connect",
    "aggregations": ["what to aggregate"]
}}

Be specific about HOW to accomplish each subtask."""

    try:
        response = call_llm(config, prompt)
        result = LLMResponseParser.extract_json(response)
        if result:
            result['subtasks'] = state['subtasks']
            state['analytical_plan'] = result
        else:
            state['analytical_plan'] = {
                'description': 'Standard aggregation',
                'subtasks': state['subtasks']
            }
    except:
        state['analytical_plan'] = {
            'description': 'Standard query',
            'subtasks': state['subtasks']
        }
    
    state['metadata']['plan_time'] = (datetime.now() - start_time).total_seconds()
    return state
import re
import logging
from typing import Dict, List, Tuple, Any
from datetime import datetime

logger = logging.getLogger(__name__)


class SQLColumnValidator:
    """Validates and fixes column names in generated SQL queries"""
    
    @staticmethod
    def validate_columns(sql: str, relevant_columns: Dict[str, List[str]], 
                        relevant_tables: List[str]) -> Tuple[bool, str, str]:
        """
        Validate and fix column names in SQL against schema
        
        IMPORTANT: This validator now understands:
        - Column aliases (AS alias_name) - these are VALID
        - Aggregate functions (SUM, COUNT, etc.) - these are VALID
        - Table names in FROM/JOIN clauses - these are NOT column names
        
        Args:
            sql: The SQL query to validate
            relevant_columns: Dict of {table_name: [column_names]}
            relevant_tables: List of table names
            
        Returns:
            (is_valid, corrected_sql, error_message)
        """
        if not sql or not sql.strip():
            return False, sql, "Empty SQL query"
        
        # Build case-insensitive lookup maps
        column_map = {}  # lowercase -> correct case
        table_map = {}   # lowercase -> correct case
        
        # Map columns with their table context
        for table, cols in relevant_columns.items():
            table_map[table.lower()] = table
            for col in cols:
                col_lower = col.lower()
                # Store both standalone and table-qualified versions
                column_map[col_lower] = col
                column_map[f"{table.lower()}.{col_lower}"] = f"{table}.{col}"
        
        # Also add tables to lookup
        for table in relevant_tables:
            table_map[table.lower()] = table
        
        corrected_sql = sql
        errors = []
        fixes_made = []
        
        # SQL keywords to ignore (expanded list)
        sql_keywords = {
            'SELECT', 'FROM', 'WHERE', 'GROUP', 'BY', 'ORDER', 'LIMIT',
            'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER', 'ON', 'AS',
            'AND', 'OR', 'NOT', 'IN', 'IS', 'NULL', 'LIKE', 'BETWEEN',
            'ASC', 'DESC', 'HAVING', 'DISTINCT', 'COUNT', 'SUM', 'AVG',
            'MAX', 'MIN', 'CASE', 'WHEN', 'THEN', 'ELSE', 'END',
            'WITH', 'UNION', 'ALL', 'EXISTS', 'ANY', 'SOME'
        }
        
        # Extract table aliases from the SQL
        # Pattern: FROM table_name alias or FROM table_name AS alias
        alias_pattern = r'\b(?:FROM|JOIN)\s+(\w+)(?:\s+AS\s+|\s+)(\w+)\b'
        table_aliases = {}  # alias -> table_name
        
        for match in re.finditer(alias_pattern, sql, re.IGNORECASE):
            table_name = match.group(1)
            alias = match.group(2)
            # Only if alias is not a SQL keyword
            if alias.upper() not in sql_keywords:
                table_aliases[alias.lower()] = table_name
                logger.debug(f"Found table alias: {alias} -> {table_name}")
        
        # Extract column aliases (AS clauses)
        # Pattern: column_expression AS alias_name
        alias_col_pattern = r'\s+AS\s+(\w+)'
        column_aliases = set()
        
        for match in re.finditer(alias_col_pattern, sql, re.IGNORECASE):
            alias = match.group(1)
            if alias.upper() not in sql_keywords:
                column_aliases.add(alias.lower())
                logger.debug(f"Found column alias: {alias}")
        
        # Fix table names (case-insensitive replacement)
        for table_lower, table_correct in table_map.items():
            # Match table name as whole word (not part of another word)
            pattern = r'\b' + re.escape(table_lower) + r'\b'
            
            # Find all matches
            matches = list(re.finditer(pattern, corrected_sql, re.IGNORECASE))
            
            for match in reversed(matches):  # Reverse to maintain positions
                matched_text = match.group()
                if matched_text != table_correct:
                    # Replace with correct case
                    corrected_sql = (
                        corrected_sql[:match.start()] + 
                        table_correct + 
                        corrected_sql[match.end():]
                    )
                    fixes_made.append(f"Table: {matched_text} → {table_correct}")
        
        # Validate column references
        # Pattern to match identifiers (columns)
        identifier_pattern = r'(?:(\w+)\.)?(\w+)'
        
        potential_columns = []
        for match in re.finditer(identifier_pattern, corrected_sql, re.IGNORECASE):
            table_or_alias = match.group(1)
            column_part = match.group(2)
            
            # Skip SQL keywords
            if column_part.upper() in sql_keywords:
                continue
            
            # Skip if it's a known column alias (calculated columns)
            if column_part.lower() in column_aliases:
                logger.debug(f"Skipping column alias: {column_part}")
                continue
            
            # Skip if it's a table name (not a column reference)
            if column_part.lower() in table_map:
                logger.debug(f"Skipping table name: {column_part}")
                continue
            
            # Skip if it's a table alias
            if column_part.lower() in table_aliases:
                logger.debug(f"Skipping table alias: {column_part}")
                continue
            
            # Check if this is in a context where it shouldn't be validated
            # (e.g., after FROM or JOIN keywords)
            start_pos = match.start()
            
            # Get context before the match (last 20 chars)
            context_start = max(0, start_pos - 20)
            context = corrected_sql[context_start:start_pos].upper()
            
            # Skip if it appears after FROM or JOIN (it's a table reference)
            if re.search(r'\b(?:FROM|JOIN)\s*$', context):
                logger.debug(f"Skipping table reference after FROM/JOIN: {column_part}")
                continue
            
            potential_columns.append((table_or_alias, column_part, match.start(), match.end()))
        
        # Sort by position (reversed) to maintain string positions during replacement
        potential_columns = sorted(potential_columns, key=lambda x: x[2], reverse=True)
        
        # Validate and fix each column reference
        for table_or_alias, column_part, start_pos, end_pos in potential_columns:
            # Resolve table alias to actual table name
            actual_table = None
            if table_or_alias:
                table_or_alias_lower = table_or_alias.lower()
                if table_or_alias_lower in table_aliases:
                    actual_table = table_aliases[table_or_alias_lower]
                else:
                    actual_table = table_or_alias
            
            # Build the full column reference
            if table_or_alias:
                full_ref = f"{table_or_alias}.{column_part}"
                full_ref_lower = full_ref.lower()
            else:
                full_ref = column_part
                full_ref_lower = column_part.lower()
            
            # Check if column exists
            found = False
            
            # Try exact match first
            if full_ref_lower in column_map:
                correct_name = column_map[full_ref_lower]
                if full_ref != correct_name:
                    corrected_sql = (
                        corrected_sql[:start_pos] + 
                        correct_name + 
                        corrected_sql[end_pos:]
                    )
                    fixes_made.append(f"Column: {full_ref} → {correct_name}")
                found = True
            
            # If not found and we have a table, check in that table's columns
            elif actual_table:
                actual_table_lower = actual_table.lower()
                if actual_table_lower in table_map:
                    correct_table = table_map[actual_table_lower]
                    if correct_table in relevant_columns:
                        table_cols = relevant_columns[correct_table]
                        # Check if column exists in this table (case-insensitive)
                        for col in table_cols:
                            if col.lower() == column_part.lower():
                                correct_col_ref = f"{table_or_alias}.{col}"
                                if full_ref != correct_col_ref:
                                    corrected_sql = (
                                        corrected_sql[:start_pos] + 
                                        correct_col_ref + 
                                        corrected_sql[end_pos:]
                                    )
                                    fixes_made.append(f"Column: {full_ref} → {correct_col_ref}")
                                found = True
                                break
            
            # If still not found, try without table qualifier
            if not found and not table_or_alias:
                col_lower = column_part.lower()
                for key, value in column_map.items():
                    if '.' not in key and key == col_lower:
                        if column_part != value:
                            corrected_sql = (
                                corrected_sql[:start_pos] + 
                                value + 
                                corrected_sql[end_pos:]
                            )
                            fixes_made.append(f"Column: {column_part} → {value}")
                        found = True
                        break
            
            # Only report as error if:
            # 1. Not found in schema
            # 2. Not a keyword
            # 3. Not an alias
            # 4. Looks like it should be a column (length > 1)
            if not found and len(column_part) > 1:
                # Final check: is it a function or expression?
                # Skip validation for common patterns
                skip_patterns = [
                    r'^\d+$',  # Numbers
                    r'^[\'"].*[\'"]$',  # String literals
                ]
                
                should_skip = any(re.match(pattern, column_part) for pattern in skip_patterns)
                
                if not should_skip:
                    # This might be legitimate (aggregate result, subquery column, etc.)
                    # Only log as debug, don't fail validation
                    logger.debug(f"Unknown column reference (may be valid): {full_ref}")
        
        # Log fixes
        if fixes_made:
            logger.info(f"Applied {len(fixes_made)} column/table name fixes:")
            for fix in fixes_made[:5]:  # Show first 5
                logger.info(f"  - {fix}")
            if len(fixes_made) > 5:
                logger.info(f"  ... and {len(fixes_made) - 5} more")
        
        # Consider validation successful if we made fixes or found no critical errors
        is_valid = True  # Be permissive - SQL execution will catch real errors
        error_msg = "; ".join(errors) if errors else ""
        
        return is_valid, corrected_sql, error_msg
def sql_generator_node(state: AgentState) -> AgentState:
    """
    Minimal SQL generation - only uses selected tables, max 2 attempts
    No full schema refresh, just uses what table_selector already chose
    """
    start_time = datetime.now()
    
    config = state['system_config']
    
    logger.info("=== SQL Generation (Minimal - Selected Tables Only) ===")
    
    # DON'T refresh from database - trust table selector
    # Just verify tables exist (simple check)
    adapter = state['db_adapter']
    available_tables = adapter.get_tables()
    
    valid_tables = []
    for table in state['relevant_tables']:
        if table in available_tables:
            valid_tables.append(table)
            logger.info(f"✓ Table '{table}' exists")
        else:
            logger.warning(f"✗ Table '{table}' NOT in database, skipping")
    
    if not valid_tables:
        state['error'] = "None of the selected tables exist in database"
        state['sql_query'] = ""
        return state
    
    # Use ONLY the columns that were already selected
    # Don't fetch anything new from database
    selected_columns_info = ""
    for table in valid_tables:
        cols = state['relevant_columns'].get(table, [])
        if cols:
            selected_columns_info += f"\n{table}: {', '.join(cols)}"
        else:
            logger.warning(f"Table '{table}' has no columns selected")
    
    # MINIMAL PROMPT - only essential info
    prompt = f"""Generate a SQLite query.

Question: {state['normalized_question']}

Available Tables & Columns:
{selected_columns_info}

Tasks:
{chr(10).join(['- ' + t for t in state['subtasks'][:3]])}

Rules:
1. Use ONLY tables and columns listed above
2. Use exact names (case-sensitive)
3. Use Window functions for effeciency
3. Valid SQLite syntax only
4. GROUP BY when aggregating
5. ORDER BY for rankings
6. LIMIT for top N

Return SQL in ```sql``` block."""

    gpt_oss_model = config.ollama_sql_model or "groq/llama-3.1-70b-versatile"
    
    # MAX 2 ATTEMPTS (not 3)
    max_retries = 2
    
    for attempt in range(max_retries):
        try:
            logger.info(f"Calling {gpt_oss_model} (attempt {attempt + 1}/{max_retries})...")
            
            response = call_llm(config, prompt, gpt_oss_model)
            
            if not response:
                if attempt < max_retries - 1:
                    logger.warning("No response, waiting 6s before retry...")
                    time.sleep(6)
                    continue
                else:
                    state['error'] = "No response from LLM after 2 attempts"
                    state['sql_query'] = ""
                    return state
            
            # Extract SQL
            sql = LLMResponseParser.extract_sql(response)
            logger.info(f"Generated SQL ({len(sql)} chars)")
            
            # Basic validation only
            is_valid, error = SQLValidator.validate(sql)
            
            if not is_valid:
                logger.warning(f"SQL validation warning: {error}")
                # Store anyway - let database execution show real error
            
            # NO column validation - trust the LLM
            # Just store the SQL as-is
            state['sql_query'] = sql
            state['sql_generation_metadata'] = {
                'model': gpt_oss_model,
                'attempt_number': attempt + 1,
                'validation_skipped': True
            }
            
            logger.info("✓ SQL generation successful")
            return state  # Success - exit immediately
            
        except Exception as e:
            error_str = str(e)
            
            # Check if rate limit error
            if "rate_limit" in error_str.lower():
                # Extract wait time
                wait_match = re.search(r'try again in ([\d.]+)\s*(ms|s)', error_str)
                
                if wait_match:
                    wait_value = float(wait_match.group(1))
                    unit = wait_match.group(2)
                    wait_time = (wait_value / 1000 if unit == 'ms' else wait_value) + 1.0
                else:
                    wait_time = 6.0
                
                if attempt < max_retries - 1:
                    logger.warning(f"⏳ Rate limit. Waiting {wait_time:.1f}s before attempt {attempt + 2}...")
                    time.sleep(wait_time)
                    continue
                else:
                    logger.error(f"❌ Rate limit after {max_retries} attempts")
                    state['error'] = f"Rate limit hit. Wait 30 seconds and try again."
                    state['sql_query'] = ""
                    return state
            else:
                # Non-rate-limit error
                if attempt < max_retries - 1:
                    logger.warning(f"Error on attempt {attempt + 1}: {e}")
                    logger.info("Waiting 6s before retry...")
                    time.sleep(6)
                    continue
                else:
                    logger.error(f"❌ Failed after {max_retries} attempts: {e}")
                    state['error'] = f"SQL generation failed: {str(e)[:150]}"
                    state['sql_query'] = ""
                    return state
    
    # This should never be reached, but just in case
    state['error'] = "SQL generation failed for unknown reason"
    state['sql_query'] = ""
    
    state['metadata']['sql_gen_time'] = (datetime.now() - start_time).total_seconds()
    return state

def execute_query_node(state: AgentState) -> AgentState:
    """Execute the SQL query"""
    start_time = datetime.now()
    
    adapter = state['db_adapter']
    config = state['system_config']
    
    # Check if we have a valid SQL query
    if not state.get('sql_query') or state['sql_query'].strip() == "":
        logger.error("❌ No SQL query to execute")
        state['error'] = "No SQL query was generated"
        state['query_result'] = {'data': [], 'columns': []}
        return state
    
    # Check if there was an error in generation
    if state.get('error'):
        logger.error(f"❌ Cannot execute due to prior error: {state['error']}")
        state['query_result'] = {'data': [], 'columns': []}
        return state
    
    try:
        logger.info(f"Executing SQL query...")
        results, columns = adapter.execute_query(state['sql_query'], config.max_rows)
        
        state['query_result'] = {
            'data': results,
            'columns': columns
        }
        
        logger.info(f"✓ Retrieved {len(results)} rows × {len(columns)} columns")
        
    except Exception as e:
        logger.error(f"❌ Query execution failed: {e}")
        state['error'] = f"SQL execution error: {str(e)}"
        state['query_result'] = {'data': [], 'columns': []}
    
    state['metadata']['exec_time'] = (datetime.now() - start_time).total_seconds()
    return state


def visualization_decision_node(state: AgentState) -> AgentState:
    """ENHANCED: Decide if visualization is needed with better context"""
    start_time = datetime.now()
    
    config = state['system_config']
    question = state['normalized_question']
    result_data = state['query_result']['data']
    result_columns = state['query_result']['columns']
    
    if not result_data or len(result_data) == 0:
        state['needs_visualization'] = False
        state['visualization_params'] = {}
        return state
    
    df = pd.DataFrame(result_data, columns=result_columns)
    
    # NEW: Provide actual data samples for better decision
    sample_data = df.head(10).to_dict('records')
    
    # NEW: Analyze data structure
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    data_summary = {
        'row_count': len(df),
        'numeric_columns': numeric_cols,
        'categorical_columns': categorical_cols,
        'has_percentages': any('share' in col.lower() or 'percent' in col.lower() or '%' in str(col) 
                               for col in result_columns),
        'has_aggregations': any('total' in col.lower() or 'sum' in col.lower() or 'count' in col.lower() 
                                for col in result_columns)
    }
    
    # ENHANCED: More detailed prompt with actual data
    prompt = f"""You are a data visualization expert. Analyze if this query result needs visualization and what type.

ORIGINAL QUESTION: {question}

SUBTASKS COMPLETED:
{chr(10).join(['- ' + task for task in state.get('subtasks', [])])}

SQL QUERY EXECUTED:
{state['sql_query'][:300]}

RESULT STRUCTURE:
- Total rows: {len(df)}
- Columns: {', '.join(result_columns)}
- Numeric columns: {', '.join(numeric_cols) if numeric_cols else 'None'}
- Categorical columns: {', '.join(categorical_cols) if categorical_cols else 'None'}

DATA SAMPLE (first 10 rows):
{json.dumps(sample_data, indent=2, default=str)[:1000]}

ANALYSIS:
{json.dumps(data_summary, indent=2)}

VISUALIZATION RULES:
1. **PIE CHART**: Use when showing percentage/share breakdown (look for % or "share" in column names)
   - ONLY if there's a categorical dimension and a percentage/share value
   - Example: "share of each NBFC" → pie chart with NBFC names and share percentages

2. **BAR CHART**: Use for comparisons across categories
   - When comparing amounts/counts across different groups
   - Example: "sales by region" → bar chart

3. **LINE CHART**: Use for trends over time
   - When there's a time dimension (date, month, year)
   - Example: "monthly revenue" → line chart

4. **SCATTER PLOT**: Use for relationships between two numeric variables
   - Example: "price vs quantity" → scatter

5. **NO VISUALIZATION**: Use when:
   - Single row with summary statistics
   - Text-heavy data with no clear visual pattern
   - Already aggregated to 1-2 values

CRITICAL INSTRUCTIONS:
- Look at the ACTUAL data sample to understand what's being shown
- Match visualization type to the question intent
- For "share" or "percentage" queries → ALWAYS consider pie chart first
- Identify the categorical dimension (x-axis) and metric (y-axis/values)
- Use EXACT column names from the result

Return JSON:
{{
    "needs_visualization": true/false,
    "chart_type": "bar|line|scatter|pie|none",
    "x_column": "exact column name for categories/labels (or null)",
    "y_column": "exact column name for values/metrics (or null)",
    "values_column": "for pie charts, the column with percentages/shares",
    "names_column": "for pie charts, the column with category names",
    "color_column": "column for color grouping (or null)",
    "title": "descriptive chart title based on the question",
    "reasoning": "explain WHY this visualization type and WHICH columns to use"
}}

EXAMPLE for "share of each NBFC":
{{
    "needs_visualization": true,
    "chart_type": "pie",
    "x_column": null,
    "y_column": null,
    "values_column": "share_percentage",
    "names_column": "nbfc",
    "color_column": null,
    "title": "Share of Each NBFC in Loan Disbursement",
    "reasoning": "Question asks for share breakdown by NBFC. Pie chart is ideal for showing percentage distribution across categories. Using 'nbfc' for labels and 'share_percentage' for values."
}}"""

    try:
        response = call_llm(config, prompt)
        result = LLMResponseParser.extract_json(response)
        
        if result:
            state['needs_visualization'] = result.get('needs_visualization', False)
            
            # Store ALL parameters including pie-specific ones
            state['visualization_params'] = {
                'chart_type': result.get('chart_type', 'none'),
                'x_column': result.get('x_column'),
                'y_column': result.get('y_column'),
                'values_column': result.get('values_column'),  # NEW: For pie charts
                'names_column': result.get('names_column'),    # NEW: For pie charts
                'color_column': result.get('color_column'),
                'title': result.get('title', 'Results'),
                'reasoning': result.get('reasoning', '')
            }
            
            logger.info(f"Visualization decision: {state['needs_visualization']}")
            logger.info(f"Chart type: {state['visualization_params']['chart_type']}")
            logger.info(f"Reasoning: {state['visualization_params']['reasoning']}")
            
            # Validate that specified columns exist
            if state['needs_visualization']:
                available_cols = set(result_columns)
                params = state['visualization_params']
                
                # Check all specified columns exist
                for key in ['x_column', 'y_column', 'values_column', 'names_column', 'color_column']:
                    col = params.get(key)
                    if col and col not in available_cols:
                        logger.warning(f"Column '{col}' specified for {key} not found in results. Available: {result_columns}")
                        # Try to find a close match
                        close_match = None
                        for available in available_cols:
                            if col.lower() in available.lower() or available.lower() in col.lower():
                                close_match = available
                                break
                        
                        if close_match:
                            logger.info(f"Auto-correcting '{col}' → '{close_match}'")
                            params[key] = close_match
                        else:
                            logger.error(f"No match found for '{col}', disabling visualization")
                            state['needs_visualization'] = False
                            break
        else:
            logger.warning("Could not parse visualization decision")
            state['needs_visualization'] = False
            state['visualization_params'] = {}
            
    except Exception as e:
        logger.error(f"Viz decision failed: {e}")
        state['needs_visualization'] = False
        state['visualization_params'] = {}
    
    state['metadata']['viz_decision_time'] = (datetime.now() - start_time).total_seconds()
    return state



def visualization_generator_node(state: AgentState) -> AgentState:
    """Generate detailed visualization based on parameters"""
    start_time = datetime.now()
    
    if not state.get('needs_visualization', False):
        state['chart'] = None
        return state
    
    try:
        data = state['query_result']['data']
        columns = state['query_result']['columns']
        params = state['visualization_params']
        
        if not data or len(data) == 0:
            state['chart'] = None
            return state
        
        df = pd.DataFrame(data, columns=columns)
        chart_type = params.get('chart_type', 'bar')
        
        fig = None
        
        if chart_type == 'bar':
            x_col = params.get('x_column') or columns[0]
            y_col = params.get('y_column') or (columns[1] if len(columns) > 1 else columns[0])
            color_col = params.get('color_column')
            
            fig = px.bar(
                df, 
                x=x_col, 
                y=y_col,
                color=color_col,
                title=params.get('title', 'Results'),
                labels={x_col: x_col.replace('_', ' ').title(), y_col: y_col.replace('_', ' ').title()}
            )
            
        elif chart_type == 'line':
            x_col = params.get('x_column') or columns[0]
            y_col = params.get('y_column') or (columns[1] if len(columns) > 1 else columns[0])
            color_col = params.get('color_column')
            
            fig = px.line(
                df,
                x=x_col,
                y=y_col,
                color=color_col,
                title=params.get('title', 'Trend'),
                markers=True
            )
            
        elif chart_type == 'scatter':
            x_col = params.get('x_column') or columns[0]
            y_col = params.get('y_column') or (columns[1] if len(columns) > 1 else columns[0])
            color_col = params.get('color_column')
            
            fig = px.scatter(
                df,
                x=x_col,
                y=y_col,
                color=color_col,
                title=params.get('title', 'Scatter Plot'),
                size_max=15
            )
            
        elif chart_type == 'pie':
            names_col = params.get('x_column') or columns[0]
            values_col = params.get('y_column') or (columns[1] if len(columns) > 1 else columns[0])
            
            fig = px.pie(
                df,
                names=names_col,
                values=values_col,
                title=params.get('title', 'Distribution')
            )
            
        elif chart_type == 'heatmap':
            fig = go.Figure(data=go.Heatmap(
                z=df.select_dtypes(include=['number']).values.T,
                x=df.index,
                y=df.select_dtypes(include=['number']).columns,
                colorscale='Viridis'
            ))
            fig.update_layout(title=params.get('title', 'Heatmap'))
        
        if fig:
            fig.update_layout(
                template='plotly_white',
                height=500,
                showlegend=True
            )
            state['chart'] = fig
        else:
            state['chart'] = None
            
    except Exception as e:
        logger.error(f"Viz generation failed: {e}")
        state['chart'] = None
    
    state['metadata']['viz_gen_time'] = (datetime.now() - start_time).total_seconds()
    return state


def route_after_intent(state: AgentState) -> str:
    if state.get('error'):
        return END
    return "normalizer" if state.get('is_clear', False) else END


def route_after_verification(state: AgentState) -> str:
    """Route based on verification result"""
    if state.get('verification_passed', False):
        return "refiner"
    else:
        return "table_select"
def route_after_judge(state: AgentState) -> str:
    """Route to execution regardless of validation result"""
    if state.get('sql_validation_passed', False):
        logger.info("✅ SQL validation passed")
    else:
        logger.warning("⚠️ SQL validation failed, executing anyway")
    
    # Always execute - let SQL execution errors speak for themselves
    return "execute"

def route_after_execute(state: AgentState) -> str:
    """Route to visualization decision after execution"""
    if state.get('error'):
        return END
    return "viz_decision"


def route_after_viz_decision(state: AgentState) -> str:
    """Route based on visualization decision"""
    if state.get('needs_visualization', False):
        return "viz_generate"
    return END

def create_workflow() -> StateGraph:
    """Simplified workflow - no validation loop"""
    workflow = StateGraph(AgentState)

    # Add all nodes (NO JUDGE NODE)
    workflow.add_node("intent", intent_analyzer_node)
    workflow.add_node("normalizer", normalizer_reasoning_node)
    workflow.add_node("table_select", table_selector_node)
    workflow.add_node("verification", verification_node)
    workflow.add_node("refiner", refiner_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("sql_gen", sql_generator_node)  # Generates SQL once
    workflow.add_node("execute", execute_query_node)  # Executes directly
    workflow.add_node("viz_decision", visualization_decision_node)
    workflow.add_node("viz_generate", visualization_generator_node)

    # Set entry point
    workflow.set_entry_point("intent")

    # Define edges (LINEAR FLOW - NO LOOPS)
    workflow.add_conditional_edges(
        "intent",
        route_after_intent,
        {"normalizer": "normalizer", END: END}
    )

    workflow.add_edge("normalizer", "table_select")
    workflow.add_edge("table_select", "verification")
    
    workflow.add_conditional_edges(
        "verification",
        route_after_verification,
        {"refiner": "refiner", "table_select": "table_select"}
    )
    
    workflow.add_edge("refiner", "planner")
    workflow.add_edge("planner", "sql_gen")
    
    # CRITICAL: Direct edge from SQL generation to execution (NO JUDGE)
    workflow.add_edge("sql_gen", "execute")
    
    workflow.add_conditional_edges(
        "execute",
        route_after_execute,
        {"viz_decision": "viz_decision", END: END}
    )
    
    workflow.add_conditional_edges(
        "viz_decision",
        route_after_viz_decision,
        {"viz_generate": "viz_generate", END: END}
    )
    
    workflow.add_edge("viz_generate", END)

    return workflow.compile()
def process_question(
    question: str,
    db_path: str,
    db_type: str,
    system_config: SystemConfig,
    clarification_count: int = 0
) -> Tuple[str, Optional[pd.DataFrame], Optional[go.Figure], int]:
    
    if not question.strip():
        return "Please enter a question", None, None, 0

    adapter = None
    
    try:
        db_config = DatabaseConfig(
            db_type=db_type,
            connection_string=db_path,
            max_rows=system_config.max_rows
        )
        
        if db_type.lower() == "sqlite":
            adapter = SQLiteAdapter(db_config)
        else:
            adapter = GenericDatabaseAdapter(db_config)
        
        full_schema = SchemaCache.get_schema(db_path, adapter)
        
    except Exception as e:
        return f"Database error: {e}", None, None, 0

    try:
        initial_state = AgentState(
            question=question,
            is_clear=False,
            clarification_message="",
            clarification_count=clarification_count,
            normalized_question="",
            subtasks=[],
            complexity="medium",
            execution_mode=ExecutionMode.LIGHT_PLAN.value,
            db_adapter=adapter,
            full_schema_cache=full_schema,
            relevant_tables=[],
            relevant_columns={},
            refined_schema_str="",
            analytical_plan={},
            sql_query="",
            sql_generation_metadata={},  # Just metadata, no validation fields
            query_result={'data': [], 'columns': []},
            needs_visualization=False,
            visualization_params={},
            chart=None,
            error="",
            metadata={},
            system_config=system_config,
            verification_passed=False
        )
        
        app = create_workflow()
        final = app.invoke(initial_state)
        
        adapter.close()
        
        # Check for errors FIRST
        if final.get('error'):
            error_msg = final['error']
            sql_query = final.get('sql_query', '')
            
            response = f"❌ Error: {error_msg}\n\n"
            
            if sql_query:
                response += f"Generated SQL:\n```sql\n{sql_query}\n```\n\n"
                response += "You can try:\n"
                response += "1. Simplifying your question\n"
                response += "2. Waiting 30 seconds (if rate limited)\n"
                response += "3. Being more specific about column names"
            
            return response, None, None, 0
        
        if not final.get('is_clear', False):
            return final.get('clarification_message', 'Unclear'), None, None, final.get('clarification_count', 0)
        
        result_data = final['query_result']['data']
        result_columns = final['query_result']['columns']
        
        if not result_data:
            return f"No results found.\n\nSQL:\n```sql\n{final['sql_query']}\n```", None, None, 0
        
        df = pd.DataFrame(result_data, columns=result_columns)
        
        # Build enhanced response (WITHOUT JUDGE INFO)
        subtasks_info = "\n\n🎯 Subtasks:\n" + "\n".join([f"{i+1}. {task}" for i, task in enumerate(final.get('subtasks', []))])
        
        query_pattern = final.get('metadata', {}).get('query_pattern', 'unknown')
        pattern_info = f"\n📊 Query Pattern: {query_pattern.upper()}"
        
        # SQL generation info (NO VALIDATION SCORE)
        sql_meta = final.get('sql_generation_metadata', {})
        sql_info = f"\n\n🔧 SQL Generation:\n"
        sql_info += f"Model: {sql_meta.get('model', 'N/A')}\n"
        sql_info += f"Attempts: {sql_meta.get('attempt_number', 1)}\n"
        
        if sql_meta.get('column_fixes_applied'):
            sql_info += f"✓ Column names auto-corrected\n"
        
        if sql_meta.get('validation_warning'):
            sql_info += f"⚠️ Warning: {sql_meta.get('validation_warning')}\n"
        
        viz_info = ""
        if final.get('needs_visualization'):
            viz_params = final.get('visualization_params', {})
            viz_info = f"\n\n📈 Visualization:\nType: {viz_params.get('chart_type', 'N/A')}\nReasoning: {viz_params.get('reasoning', 'N/A')}"
        
        total_time = sum(v for v in final['metadata'].values() if isinstance(v, (int, float)))
        
        response = f"""✅ Query Completed

Question: {final['normalized_question']}
Complexity: {final['complexity']}
{pattern_info}
{subtasks_info}

Tables: {', '.join(final['relevant_tables'])}
{sql_info}

🏆 FINAL SQL:
```sql
{final['sql_query']}
```
{viz_info}

Results: {len(df)} rows × {len(df.columns)} columns
Total Time: {total_time:.2f}s
"""
        
        return response, df, final.get('chart'), 0
        
    except Exception as e:
        logger.error(f"Process error: {e}", exc_info=True)
        try:
            if adapter:
                adapter.close()
        except:
            pass
        return f"System error: {e}", None, None, 0

# Update the default values in create_ui() function:

def create_ui():
    default_db = os.getenv('DB_PATH', 'chinook.db')
    default_db_type = os.getenv('DB_TYPE', 'sqlite')
    default_api_key = os.getenv('GROQ_API_KEY', '')
    default_model = os.getenv('LLM_MODEL', 'openai/gpt-oss-20b')
    
    # NEW: Default to GPT OSS 20B for SQL generation
    default_sql_model = os.getenv('SQL_MODEL', 'openai/gpt-oss-20b')  # GPT OSS 20B equivalent
    
    with gr.Blocks(title="SQL Assistant", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🚀 Enhanced SQL Assistant (GPT OSS 20B)
        
        **Powered by GPT OSS 20B for SQL Generation**
        - 🧠 Advanced reasoning and pattern recognition
        - 🎯 Subtask decomposition
        - ✅ Smart visualization decision
        - 📊 Detailed visualization generation
        - 🔍 Schema caching & verification
        """)
        
        clarification_state = gr.State(0)
        
        with gr.Tabs():
            with gr.Tab("Query Interface"):
                with gr.Row():
                    with gr.Column(scale=2):
                        question_input = gr.Textbox(
                            label="Your Question",
                            placeholder="e.g., Show top 10 customers by revenue with market share",
                            lines=3
                        )
                        
                        with gr.Accordion("Configuration", open=False):
                            db_type_input = gr.Dropdown(
                                label="Database Type",
                                choices=["sqlite", "bigquery", "postgres", "mysql"],
                                value=default_db_type
                            )
                            
                            db_path = gr.Textbox(
                                label="Database Path/Connection",
                                value=default_db,
                                placeholder="path/to/database.db"
                            )
                            
                            data_dict_input = gr.Textbox(
                                label="Data Dictionary (Optional JSON)",
                                placeholder='{"database": "MyDB", "tables": [...]}',
                                lines=5
                            )
                            
                            api_key_input = gr.Textbox(
                                label="API Key (Groq/OpenAI)",
                                value=default_api_key,
                                type="password"
                            )
                            
                            model_input = gr.Textbox(
                                label="Main Model (for reasoning)",
                                value=default_model,
                                info="Used for intent analysis, planning, judging"
                            )
                            
                            # UPDATED: Changed label and default
                            sql_model_input = gr.Textbox(
                                label="SQL Generation Model (GPT OSS 20B)",
                                value=default_sql_model,
                                info="Model used specifically for SQL query generation"
                            )
                            
                            judge_model_input = gr.Textbox(
                                label="Judge Model",
                                value="groq/llama-3.1-8b-instant",
                                info="Model used to score SQL candidates"
                            )
                            
                            temperature_input = gr.Slider(
                                label="Temperature",
                                minimum=0.0,
                                maximum=1.0,
                                value=0.1,
                                step=0.05,
                                info="Lower = more deterministic, Higher = more creative"
                            )
                            
                            max_clarifications_input = gr.Slider(
                                label="Max Clarifications",
                                minimum=1,
                                maximum=5,
                                value=3,
                                step=1
                            )
                            
                            max_rows_input = gr.Slider(
                                label="Max Result Rows",
                                minimum=100,
                                maximum=5000,
                                value=1000,
                                step=100
                            )
                        
                        with gr.Row():
                            submit_btn = gr.Button("🚀 Generate SQL", variant="primary", size="lg")
                            clear_btn = gr.Button("🔄 Clear", size="sm")
                            clear_cache_btn = gr.Button("🗑️ Clear Cache", size="sm")
                    
                    with gr.Column(scale=3):
                        response_output = gr.Textbox(
                            label="Response",
                            lines=20,
                            interactive=False
                        )
                        
                        results_table = gr.Dataframe(
                            label="Query Results",
                            interactive=False,
                            wrap=True
                        )
                        
                        chart_output = gr.Plot(label="Visualization")
            
            with gr.Tab("📚 Documentation"):
                gr.Markdown("""
                ### SQL Generation with GPT OSS 20B
                
                **Why GPT OSS 20B?**
                - Superior SQL generation capabilities
                - Better understanding of complex schema relationships
                - More accurate column name handling
                - Advanced reasoning for multi-step queries
                
                **Model Architecture**
                - Uses GPT OSS 20B (via Groq API: `groq/llama-3.1-70b-versatile`)
                - Generates 3 candidate queries with different approaches
                - Each candidate is validated and auto-corrected
                - Judge model scores candidates for best selection
                
                **Three Query Approaches**
                1. **Simple & Direct**: Straightforward SELECT, minimal complexity
                2. **Structured with CTEs**: Uses WITH clauses for clarity
                3. **Optimized**: Performance-focused with efficient JOINs
                
                **Supported Query Patterns**
                - ✅ Top N / Bottom N rankings
                - ✅ Market share / percentage calculations
                - ✅ Comparisons (vs, year-over-year, etc.)
                - ✅ Aggregations (sum, avg, count, etc.)
                - ✅ Distribution / breakdown queries
                - ✅ Trend analysis over time
                - ✅ Complex multi-table JOINs
                - ✅ Window functions (RANK, ROW_NUMBER, etc.)
                
                ### Example Queries
                
                **Ranking Query**
                ```
                "Show top 10 customers by total revenue"
                → SELECT customer, SUM(revenue) FROM orders GROUP BY customer ORDER BY SUM(revenue) DESC LIMIT 10
                ```
                
                **Market Share Query**
                ```
                "What's the market share of each product category?"
                → SELECT category, SUM(sales) / (SELECT SUM(sales) FROM products) * 100 as share FROM products GROUP BY category
                ```
                
                **Comparison Query**
                ```
                "Compare Q1 vs Q2 sales"
                → Uses CASE statements or CTEs to calculate per-quarter sales
                ```
                
                **Trend Analysis**
                ```
                "Show monthly sales trend for 2023"
                → SELECT strftime('%Y-%m', date) as month, SUM(sales) FROM orders WHERE year = 2023 GROUP BY month ORDER BY month
                ```
                
                ### Configuration
                
                **API Keys**
                - Groq API: Get free key at https://console.groq.com
                - OpenAI API: Alternative option (set model to `gpt-4` or `gpt-3.5-turbo`)
                
                **Model Options**
                - `groq/llama-3.1-70b-versatile` - Best for SQL (recommended)
                - `groq/llama-3.1-8b-instant` - Faster, good for simple queries
                - `gpt-4` - OpenAI option (requires OpenAI API key)
                - `gpt-3.5-turbo` - Faster OpenAI option
                
                **Temperature Setting**
                - 0.0-0.2: Deterministic, consistent SQL
                - 0.3-0.5: Balanced creativity
                - 0.6-1.0: More varied solutions (not recommended for SQL)
                """)
        
        def process_query(question, db_type, db_path_val, data_dict_str, api_key, model_name,
                         sql_model, judge_model, temperature, 
                         max_clarif, max_rows, clarif_count):
            
            logger.info(f"=== Processing Query with GPT OSS 20B ===")
            logger.info(f"Question: {question[:100]}")
            logger.info(f"SQL Model: {sql_model}")
            
            if not api_key.strip():
                return "⚠️ Please provide an API key", None, None, 0
            
            if not db_path_val.strip():
                return "⚠️ Please provide a database path", None, None, 0
            
            data_dict = None
            if data_dict_str.strip():
                try:
                    data_dict = json.loads(data_dict_str)
                    logger.info("Data dictionary loaded")
                except json.JSONDecodeError as e:
                    return f"⚠️ Invalid data dictionary JSON: {e}", None, None, 0
            
            # Use the SQL-specific model for generation
            system_config = SystemConfig(
                llm_provider="litellm",
                api_key=api_key,
                model_name=model_name,
                ollama_sql_model=sql_model,  # This is now GPT OSS 20B
                judge_model=judge_model,
                temperature=temperature,
                max_clarifications=int(max_clarif),
                max_rows=int(max_rows),
                data_dictionary=data_dict
            )
            
            response, df, chart, new_clarif = process_question(
                question, 
                db_path_val,
                db_type,
                system_config,
                clarif_count
            )
            
            return response, df, chart, new_clarif
        
        def clear_all():
            return "", None, None, 0
        
        def clear_schema_cache():
            SchemaCache.clear()
            return "✅ Schema cache cleared"
        
        submit_btn.click(
            fn=process_query,
            inputs=[
                question_input, db_type_input, db_path, data_dict_input,
                api_key_input, model_input, sql_model_input,  # Changed from ollama_sql_model_input
                judge_model_input, temperature_input, max_clarifications_input, 
                max_rows_input, clarification_state
            ],
            outputs=[response_output, results_table, chart_output, clarification_state]
        )
        
        clear_btn.click(
            fn=clear_all,
            outputs=[question_input, results_table, chart_output, clarification_state]
        )
        
        clear_cache_btn.click(
            fn=clear_schema_cache,
            outputs=[response_output]
        )
    
    return demo


def print_startup_banner():

    logger.info("SQL Assistant starting...")


if __name__ == "__main__":
    print_startup_banner()
    try:
        demo = create_ui()
        logger.info("🚀 Service running...")
        logger.info("Make sure Ollama is running: ollama serve")
        logger.info("Required Ollama model: sqlcoder:7b-q5_1")
        demo.launch(show_error=True, share=False)
    except Exception as e:
        logger.error(f"Launch failed: {e}", exc_info=True)
        sys.exit(1)
