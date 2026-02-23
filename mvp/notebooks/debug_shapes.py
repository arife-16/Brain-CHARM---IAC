
# DEBUG SCRIPT
# Paste this into a new cell in your notebook (04_build_features_and_baselines.ipynb)
# and run it instead of the full loop.

print("--- DEBUGGING SHAPE MISMATCH ---")

error_log = []
shapes_fc = []
shapes_charm = []

for idx, row in tqdm(df_valid.iterrows(), total=len(df_valid)):
    fpath = roi_paths[idx]
    
    try:
        # Load Data
        ts_data = np.load(fpath)['data']
        
        # 1. Check FC Shape
        fc_vec = compute_static_fc(ts_data)
        shapes_fc.append(fc_vec.shape)
        
        # 2. Check CHARM Shape
        ts_sub = ts_data[::2] 
        D2 = pairwise_sq_dists(ts_sub)
        
        mask = D2 > 0
        sigma = np.median(D2[mask]) if np.any(mask) else 1.0
        
        W_hat = charm_kernel(D2, sigma)
        P = diffuse_and_markov(W_hat, t=T_SCALE)
        
        # Capture Y shape before feature extraction
        Y_emb, _ = spectral_embed(P, k=K_DIM)
        
        charm_vec = extract_charm_features(Y_emb)
        shapes_charm.append(charm_vec.shape)
        
        # Validate immediately
        expected_fc = 100 * 99 // 2  # 4950
        expected_charm = K_DIM * 5   # 35
        
        if fc_vec.shape[0] != expected_fc:
            print(f"FAIL FC: {row['subject']} {row['session']} - Shape {fc_vec.shape}, TS Shape {ts_data.shape}")
            
        if charm_vec.shape[0] != expected_charm:
            print(f"FAIL CHARM: {row['subject']} {row['session']} - Vec Shape {charm_vec.shape}, Y Shape {Y_emb.shape}, TS Sub Shape {ts_sub.shape}")
            
    except Exception as e:
        print(f"CRASH: {row['subject']} {row['session']} - {e}")
        error_log.append((idx, str(e)))

# Summary
from collections import Counter
print("\n--- SUMMARY ---")
print(f"Unique FC Shapes: {Counter(shapes_fc)}")
print(f"Unique CHARM Shapes: {Counter(shapes_charm)}")

if len(set(shapes_fc)) > 1:
    print("!! PROBLEM DETECTED IN FC SHAPES !!")
if len(set(shapes_charm)) > 1:
    print("!! PROBLEM DETECTED IN CHARM SHAPES !!")
