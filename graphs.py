import matplotlib.pyplot as plt

# Data from your CPU training run
epochs = list(range(1, 21))

train_acc = [0.6844, 0.7567, 0.7921, 0.8117, 0.8265, 0.8387, 0.8469,
             0.8527, 0.8574, 0.8622, 0.8669, 0.8714, 0.8759, 0.8791,
             0.8816, 0.8817, 0.8872, 0.8888, 0.8911, 0.8918]

val_acc  = [0.7172, 0.7482, 0.8304, 0.7542, 0.8300, 0.8655, 0.8780,
            0.8094, 0.8838, 0.8842, 0.8984, 0.8929, 0.9023, 0.9158,
            0.9196, 0.8395, 0.8935, 0.9304, 0.9165, 0.9184]

train_loss = [0.6039, 0.5216, 0.4803, 0.4509, 0.4295, 0.4130, 0.3994,
              0.3908, 0.3827, 0.3755, 0.3679, 0.3601, 0.3542, 0.3500,
              0.3460, 0.3435, 0.3372, 0.3340, 0.3322, 0.3298]

val_loss  = [0.5578, 0.5399, 0.4182, 0.5178, 0.4155, 0.3702, 0.3495,
             0.4509, 0.3411, 0.3395, 0.3238, 0.3241, 0.3090, 0.2901,
             0.2851, 0.4016, 0.3194, 0.2674, 0.2863, 0.2917]

best_epoch = val_acc.index(max(val_acc)) + 1  # epoch 18

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

ax1.plot(epochs, train_acc, label='Train', marker='o', ms=4)
ax1.plot(epochs, val_acc,   label='Validation', marker='o', ms=4)
ax1.axvline(x=best_epoch, color='gray', linestyle='--', lw=1, label=f'Best epoch ({best_epoch})')
ax1.set_title('Accuracy per epoch')
ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy')
ax1.legend(); ax1.grid(alpha=0.3)

ax2.plot(epochs, train_loss, label='Train', marker='o', ms=4)
ax2.plot(epochs, val_loss,   label='Validation', marker='o', ms=4)
ax2.axvline(x=best_epoch, color='gray', linestyle='--', lw=1, label=f'Best epoch ({best_epoch})')
ax2.set_title('Loss per epoch')
ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
ax2.legend(); ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: training_curves.png")