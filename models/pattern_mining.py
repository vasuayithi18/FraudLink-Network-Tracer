"""
models/pattern_mining.py
------------------------
Association Rule Mining (ARM) module according to INT396 Unsupervised Learning Syllabus.
Implements:
1. Meaningful Market-Basket Item Discretization from Financial Transactions
2. Apriori Algorithm (Level-wise candidate generation using downward-closure property)
3. FP-Growth Algorithm (Frequent Pattern Tree compression without candidate generation)
4. Association Rule Extraction (Support, Confidence, Lift, Conviction)

Academic Transformation Note:
Raw numerical financial variables (continuous amounts, balance steps) cannot be directly
fed into market-basket algorithms. We discretize each transaction into categorical behavior
tokens (e.g., Transfer + Jumbo Amount + Origin Balance Wiped Out).
"""

from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules


def discretize_transactions_for_arm(df: pd.DataFrame) -> List[List[str]]:
    """
    Transform tabular continuous transaction records into categorical itemsets for ARM.
    
    Itemset Tokens Created:
    - Transaction Type: e.g. 'Type: TRANSFER', 'Type: CASH_OUT'
    - Amount Bracket:
        * Micro (< 1,000)
        * Low (1,000 - 50,000)
        * Medium (50,000 - 200,000)
        * High (200,000 - 1,000,000)
        * Jumbo (> 1,000,000)
    - Balance Behavior:
        * 'OriginBalance: WipedOut' (Account emptied completely)
        * 'OriginBalance: Zero' (Account started with zero balance)
        * 'DestBalance: WasZero' (Destination account started with zero balance)
    - Time-of-Day Window (from step % 24):
        * 'Time: Night (0-6h)'
        * 'Time: Morning (6-12h)'
        * 'Time: Afternoon (12-18h)'
        * 'Time: Evening (18-24h)'
    """
    baskets = []
    
    for _, row in df.iterrows():
        basket = []
        
        # 1. Transaction Type
        tx_type = str(row.get("type", "UNKNOWN")).upper()
        basket.append(f"Type: {tx_type}")
        
        # 2. Amount Bracket
        amt = float(row.get("amount", 0.0))
        if amt < 1000:
            basket.append("Amount: Micro (<1k)")
        elif amt < 50000:
            basket.append("Amount: Low (1k-50k)")
        elif amt < 200000:
            basket.append("Amount: Medium (50k-200k)")
        elif amt < 1000000:
            basket.append("Amount: High (200k-1M)")
        else:
            basket.append("Amount: Jumbo (>1M)")
            
        # 3. Origin Account Behavior
        old_orig = float(row.get("oldbalanceOrg", 0.0))
        new_orig = float(row.get("newbalanceOrig", 0.0))
        if old_orig > 0 and new_orig == 0:
            basket.append("Origin: WipedOut")
        elif old_orig == 0:
            basket.append("Origin: StartedZero")
        else:
            basket.append("Origin: FundsRetained")
            
        # 4. Destination Account Behavior
        old_dest = float(row.get("oldbalanceDest", 0.0))
        if old_dest == 0:
            basket.append("Dest: StartedZero")
            
        # 5. Temporal Window
        step = int(row.get("step", 1))
        hour = step % 24
        if hour < 6:
            basket.append("Time: Night")
        elif hour < 12:
            basket.append("Time: Morning")
        elif hour < 18:
            basket.append("Time: Afternoon")
        else:
            basket.append("Time: Evening")
            
        baskets.append(basket)
        
    return baskets


def encode_transaction_baskets(baskets: List[List[str]]) -> pd.DataFrame:
    """One-hot encode transaction baskets using mlxtend's TransactionEncoder."""
    te = TransactionEncoder()
    te_ary = te.fit(baskets).transform(baskets)
    return pd.DataFrame(te_ary, columns=te.columns_)


def run_apriori_rules(
    df_encoded: pd.DataFrame,
    min_support: float = 0.05,
    min_confidence: float = 0.3,
    min_lift: float = 1.0,
    max_len: int = 4
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mine frequent itemsets and extract association rules using the Apriori algorithm.
    """
    frequent_itemsets = apriori(
        df_encoded,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len
    )
    
    if frequent_itemsets.empty:
        return pd.DataFrame(), pd.DataFrame()
        
    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence
    )
    
    if not rules.empty and min_lift > 0:
        rules = rules[rules["lift"] >= min_lift]
        
    rules = _format_rules_dataframe(rules)
    return frequent_itemsets, rules


def run_fpgrowth_rules(
    df_encoded: pd.DataFrame,
    min_support: float = 0.05,
    min_confidence: float = 0.3,
    min_lift: float = 1.0,
    max_len: int = 4
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Mine frequent itemsets and extract association rules using the FP-Growth algorithm.
    """
    frequent_itemsets = fpgrowth(
        df_encoded,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len
    )
    
    if frequent_itemsets.empty:
        return pd.DataFrame(), pd.DataFrame()
        
    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence
    )
    
    if not rules.empty and min_lift > 0:
        rules = rules[rules["lift"] >= min_lift]
        
    rules = _format_rules_dataframe(rules)
    return frequent_itemsets, rules


def _format_rules_dataframe(rules: pd.DataFrame) -> pd.DataFrame:
    """Format and sort association rules for clean presentation."""
    if rules.empty:
        return rules
        
    rules = rules.copy()
    rules["Antecedents"] = rules["antecedents"].apply(lambda x: ", ".join(list(x)))
    rules["Consequents"] = rules["consequents"].apply(lambda x: ", ".join(list(x)))
    rules["Rule"] = rules["Antecedents"] + "  ➔  " + rules["Consequents"]
    rules["Support"] = rules["support"].round(4)
    rules["Confidence"] = rules["confidence"].round(4)
    rules["Lift"] = rules["lift"].round(3)
    
    # Sort primarily by Lift then Confidence
    rules = rules.sort_values(by=["Lift", "Confidence"], ascending=[False, False])
    
    display_cols = ["Rule", "Antecedents", "Consequents", "Support", "Confidence", "Lift"]
    return rules[display_cols].reset_index(drop=True)
