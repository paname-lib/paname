if __name__ == "__main__":

    ###### 1. User Entry

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    # Set random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    # Load CIFAR-10 dataset
    # Resize to 224x224 for MobileNetV3 (which expects ImageNet-sized inputs)
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),  # ImageNet normalization
        ]
    )

    # Download and load CIFAR-10
    full_train_dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=transform)

    # Split data: some for training the target model, some for attack
    n_samples = len(full_train_dataset)
    train_indices = list(range(n_samples // 4))  # Use 1/4 for target model training
    attack_fit_indices = list(range(n_samples // 2, n_samples // 2 + n_samples // 4))  # For attack fitting
    attack_audit_member_indices = list(range(n_samples // 4, n_samples // 2))  # Members (in training)
    attack_audit_nonmember_indices = list(range(n_samples // 2 + n_samples // 4, n_samples))  # Non-members

    train_dataset = Subset(full_train_dataset, train_indices)

    # Create target model with pre-trained ImageNet weights
    print("Loading pre-trained MobileNetV3...")
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    # Modify the classifier for CIFAR-10 (10 classes instead of ImageNet's 1000)
    model.classifier = nn.Sequential(
        nn.Linear(model.classifier[0].in_features, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 10)
    )

    # Fine-tune the pre-trained model on CIFAR-10
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001)  # Lower LR for fine-tuning

    print("Fine-tuning pre-trained model on CIFAR-10...")
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    model.train()
    for epoch in range(1):  # Quick fine-tuning for demo
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            print(f"Epoch {epoch}, Step {i}, Loss {loss.item()}")

            if i == 2:
                break

    print("Model fine-tuning complete.")

    # Combine member and non-member samples for audit
    audit_images = []
    audit_labels = []
    membership_ground_truth = []

    for idx in attack_audit_member_indices[:100]:  # Limit to 100 for speed
        img, label = full_train_dataset[idx]
        audit_images.append(img)
        audit_labels.append(label)
        membership_ground_truth.append(1)  # Member

    for idx in range(min(100, len(test_dataset))):  # Limit to 100 for speed
        img, label = test_dataset[idx]
        audit_images.append(img)
        audit_labels.append(label)
        membership_ground_truth.append(0)  # Non-member

    ###### 2. Paname Adapters

    # Create a simple PyTorch vision model wrapper
    from paname.estimator.pytorch_vision import PyTorchVisionEstimator

    wrapped_target_model = PyTorchVisionEstimator(model, nn.CrossEntropyLoss(reduction="none"))

    from paname.io.dataset import OnMemoryDataset

    dataset_attack_fit = OnMemoryDataset(
        [full_train_dataset[i][0] for i in attack_fit_indices[:50]],  # Limit for speed
        [full_train_dataset[i][1] for i in attack_fit_indices[:50]],
    )
    dataset_attack_audit = OnMemoryDataset(audit_images, audit_labels)

    dataloader_attack_fit = DataLoader(dataset_attack_fit, batch_size=4, shuffle=False)
    dataloader_attack_audit = DataLoader(dataset_attack_audit, batch_size=4, shuffle=False)

    ###### 3. Choose and Run Paname Attacks

    from paname.attacks.mia.loss_attack import LossMIA

    loss_mia = LossMIA(wrapped_target_model)
    loss_mia.fit(dataloader_attack_fit)  # Fit the attack (if needed)
    membership_scores_audit = loss_mia.predict(dataloader_attack_audit)

    from paname.metrics import MIAMetrics

    metrics = MIAMetrics(membership_ground_truth, membership_scores_audit)

    print("\n=== MIA Results ===")
    print(metrics)
