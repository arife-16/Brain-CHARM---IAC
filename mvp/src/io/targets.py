"""
Target extraction logic for the Stockholm Sleepy Brain Study (ds000201).

This module parses participants.tsv and BIDS metadata to construct
classification and regression targets for each fMRI run.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict

def get_sleep_condition(subject_cond: int, session_id: str) -> str:
    """
    Determine sleep condition based on randomization group and session.
    
    Sl_cond:
        1 = Sleep Deprived (SD) first (Ses 1), Normal Sleep (NS) second (Ses 2)
        2 = Normal Sleep (NS) first (Ses 1), Sleep Deprived (SD) second (Ses 2)
        
    Args:
        subject_cond (int): Value from 'Sl_cond' column (1 or 2).
        session_id (str): Session string (e.g., 'ses-1', 'ses-2').
        
    Returns:
        str: 'sleep_deprived' or 'normal_sleep' or 'unknown'
    """
    try:
        ses_num = int(session_id.replace('ses-', ''))
    except ValueError:
        return 'unknown'
        
    if pd.isna(subject_cond):
        return 'unknown'
        
    subject_cond = int(subject_cond)
    
    if subject_cond == 1:
        return 'sleep_deprived' if ses_num == 1 else 'normal_sleep'
    elif subject_cond == 2:
        return 'normal_sleep' if ses_num == 1 else 'sleep_deprived'
    else:
        return 'unknown'

def get_session_score(row: pd.Series, metric_prefix: str, session_id: str) -> Optional[float]:
    """
    Extract session-specific score from columns like 'PVTEffort1', 'PVTEffort2'.
    
    Args:
        row (pd.Series): Participant row.
        metric_prefix (str): Prefix of the metric (e.g., 'PVTEffort').
        session_id (str): Session string (e.g., 'ses-1').
        
    Returns:
        float: The score or None if not found/nan.
    """
    try:
        ses_num = int(session_id.replace('ses-', ''))
    except ValueError:
        return None
        
    col_name = f"{metric_prefix}{ses_num}"
    
    if col_name in row.index:
        val = row[col_name]
        # Handle "n/a" strings common in TSVs
        if pd.isna(val) or str(val).lower() == 'n/a':
            return None
        try:
            return float(str(val).replace(',', '.')) # Handle decimal commas
        except ValueError:
            return None
    return None

def build_targets(bids_root: Path, participants_file: Path) -> pd.DataFrame:
    """
    Scan BIDS directory and build a targets DataFrame.
    
    Args:
        bids_root (Path): Path to BIDS dataset root.
        participants_file (Path): Path to participants.tsv.
        
    Returns:
        pd.DataFrame: DataFrame with columns [subject, session, task, run, 
                                            y_class_label, y_reg_value, label_source]
    """
    # 1. Load Participants Data
    df_part = pd.read_csv(participants_file, sep='\t')
    df_part.set_index('participant_id', inplace=True)
    
    records = []
    
    # 2. Walk BIDS directory for functional runs
    # Structure: sub-X/ses-Y/func/sub-X_ses-Y_task-Z_run-W_bold.nii.gz
    # Using glob for simplicity
    
    # Iterate subjects
    for sub_dir in sorted(bids_root.glob('sub-*')):
        if not sub_dir.is_dir():
            continue
            
        sub_id = sub_dir.name
        
        # Iterate sessions
        for ses_dir in sorted(sub_dir.glob('ses-*')):
            if not ses_dir.is_dir():
                continue
                
            ses_id = ses_dir.name
            func_dir = ses_dir / 'func'
            
            if not func_dir.exists():
                continue
                
            # Iterate functional files
            for func_file in sorted(func_dir.glob('*_bold.nii.gz')):
                # Parse filename
                # sub-9001_ses-1_task-rest_bold.nii.gz
                # sub-9001_ses-1_task-hands_run-1_bold.nii.gz
                parts = func_file.name.split('_')
                task = [p for p in parts if p.startswith('task-')][0].replace('task-', '')
                
                run = 1 # Default
                run_part = [p for p in parts if p.startswith('run-')]
                if run_part:
                    run = int(run_part[0].replace('run-', ''))
                
                # 3. Match with Participant Data
                if sub_id in df_part.index:
                    part_row = df_part.loc[sub_id]
                    
                    # A. Classification Target: Sleep Condition
                    # Using 'Sl_cond'
                    if 'Sl_cond' in part_row:
                        cond = get_sleep_condition(part_row['Sl_cond'], ses_id)
                        
                        # Map to binary label: 1=SleepDeprived, 0=Normal
                        if cond == 'sleep_deprived':
                            y_class = 1
                        elif cond == 'normal_sleep':
                            y_class = 0
                        else:
                            y_class = None
                    else:
                        y_class = None
                        
                    # B. Regression Target: PVT Effort (Session specific)
                    # Using 'PVTEffort1' / 'PVTEffort2'
                    # Or 'KSS' if available (Karolinska Sleepiness Scale) - not in tsv columns directly per session?
                    # participants.tsv has 'PVTEffort1', 'PVTEffort2'
                    y_reg = get_session_score(part_row, 'PVTEffort', ses_id)
                    
                    records.append({
                        'subject': sub_id,
                        'session': ses_id,
                        'task': task,
                        'run': run,
                        'y_label': y_class, # Classification
                        'y_value': y_reg,   # Regression
                        'condition': cond,  # String label
                        'label_source': 'participants.tsv'
                    })
                else:
                    # Subject not in participants.tsv?
                    pass

    return pd.DataFrame(records)
