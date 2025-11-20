
if __name__ == "__main__":

    ###### 1. User Entry

    # Full data distribution
    from sklearn.datasets import make_classification
    X, y = make_classification(random_state=42)

    # Model training data
    X_train = X[:len(X)//4]
    y_train = y[:len(X)//4]
    
    # Attack training data (in this case separated data from same distribution)
    X_attack_fit = X[len(X)//2:]
    y_attack_fit = y[len(X)//2:]
    
    # To perform the audit
    X_attack_audit = X[:len(X)//2]
    y_attack_audit = y[:len(X)//2]
    I_attack_audit = [1]*(len(X)//4) + [0]*(len(X)//4)

    from sklearn.ensemble import RandomForestClassifier
    target_model = RandomForestClassifier(max_depth=2, random_state=0)
    target_model.fit(X_train, y_train)
    
    ###### 2. Paname Adapters
    
    # Paname adapters
    from paname.estimator.scikitlearn import ScikitLearn
    wrapped_target_model = ScikitLearn(target_model)

    from paname.io.dataset import OnMemoryDataset
    dataset_attack_fit = OnMemoryDataset(X_attack_fit, y_attack_fit)
    dataset_attack_audit = OnMemoryDataset(X_attack_audit, y_attack_audit)
    
    ###### 3. Choose and Run Paname Attacks
    
    # Choose Attack
    #TODO Registry design pattern
    
    # Run Paname Attack
    from paname.attacks.mia.mock_mia import MockMIA
    mymia = MockMIA(wrapped_target_model)
    mymia.fit(dataset_attack_fit)
    membership_scores_audit = mymia.predict(dataset_attack_audit)
    
    from paname.metrics import MIAMetrics
    metrics = MIAMetrics(I_attack_audit, membership_scores_audit)
    
    print(metrics)