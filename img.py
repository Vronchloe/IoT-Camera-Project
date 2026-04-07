import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(14, 14))
ax.set_xlim(0, 14)
ax.set_ylim(0, 14)
ax.axis('off')

C_PURPLE_FILL = '#EEEDFE';  C_PURPLE_EDGE = '#534AB7';  C_BOX_PURPLE = '#AFA9EC'
C_TEAL_FILL   = '#E1F5EE';  C_TEAL_EDGE   = '#0F6E56';  C_BOX_TEAL   = '#5DCAA5'
C_AMBER_FILL  = '#FEF3E2';  C_AMBER_EDGE  = '#C17A20'
C_GRAY_FILL   = '#F1EFE8';  C_GRAY_EDGE   = '#888780'
C_TEXT_PURPLE = '#26215C';  C_TEXT_TEAL   = '#04342C'
C_TEXT_AMBER  = '#5A3200';  C_TEXT_GRAY   = '#2C2C2A'
T_CX = 7.0   # horizontal centre

def container(ax, x, y, w, h, edge_color, label):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.05",
        linewidth=1.5, linestyle='--',
        edgecolor=edge_color, facecolor=edge_color + '18'))
    ax.text(x + w / 2, y + h - 0.13, label,
            ha='center', va='top', fontsize=8.5,
            color=edge_color, fontweight='bold', style='italic')

def box(ax, cx, cy, w, h, fill, edge, title, subtitle=None, tcolor=None):
    ax.add_patch(FancyBboxPatch(
        (cx - w/2, cy - h/2), w, h, boxstyle="round,pad=0.05",
        linewidth=1, edgecolor=edge, facecolor=fill))
    tc = tcolor or C_TEXT_GRAY
    if subtitle:
        ax.text(cx, cy + 0.12, title, ha='center', va='center',
                fontsize=7.8, fontweight='bold', color=tc)
        ax.text(cx, cy - 0.15, subtitle, ha='center', va='center',
                fontsize=6.8, color=tc)
    else:
        ax.text(cx, cy, title, ha='center', va='center',
                fontsize=7.8, fontweight='bold', color=tc)

def arrow(ax, x1, y1, x2, y2, color='#555', lw=1.2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                                connectionstyle='arc3,rad=0'))

# ══════════════════════════════════════════════════════════════
# TRAINING CONTAINER   y=9.8, h=3.8  →  bottom=9.8, top=13.6
# ══════════════════════════════════════════════════════════════
T_Y, T_H = 9.8, 3.8
container(ax, 0.3, T_Y, 13.4, T_H, C_PURPLE_EDGE,
          'Training phase — Windows 11 · NVIDIA RTX 3050 · TensorFlow/Keras')

BW, BH = 2.55, 0.85

# Row 1 (y=12.30): 3 boxes centred at T_CX
GAP1  = 0.65
SPAN1 = 3 * BW + 2 * GAP1          # 8.95
R1_X0 = T_CX - SPAN1 / 2           # 2.525
R1_CXS = [R1_X0 + BW/2,
           R1_X0 + BW + GAP1 + BW/2,
           R1_X0 + 2*BW + 2*GAP1 + BW/2]   # [3.80, 7.00, 10.20]
R1_Y  = 12.30

for i, (cx, title, sub) in enumerate(zip(R1_CXS,
        ['Kaggle dataset',   'tf.data pipeline', 'CNN training'],
        ['140k · balanced · pre-split', '7 augmentation ops', 'TF/Keras · 6 epochs'])):
    box(ax, cx, R1_Y, BW, BH, C_PURPLE_FILL, C_BOX_PURPLE, title, sub, C_TEXT_PURPLE)
    if i < 2:
        arrow(ax, cx + BW/2, R1_Y, R1_CXS[i+1] - BW/2, R1_Y, C_PURPLE_EDGE)

# Row 2 (y=10.80): 2 boxes centred at T_CX
BW2, GAP2 = 2.8, 1.2
SPAN2 = 2 * BW2 + GAP2             # 7.0
R2_X0 = T_CX - SPAN2 / 2          # 3.5
R2_CXS = [R2_X0 + BW2/2,
           R2_X0 + BW2 + GAP2 + BW2/2]     # [4.90, 8.90]
R2_Y  = 10.80

for i, (cx, title, sub) in enumerate(zip(R2_CXS,
        ['SavedModel export', 'TFLite conversion'],
        ['model.export()',    '9.36 MB → 2.5 MB'])):
    box(ax, cx, R2_Y, BW2, BH, C_PURPLE_FILL, C_BOX_PURPLE, title, sub, C_TEXT_PURPLE)
    if i < 1:
        arrow(ax, cx + BW2/2, R2_Y, R2_CXS[i+1] - BW2/2, R2_Y, C_PURPLE_EDGE)

# L-bend: CNN training bottom → SavedModel top
# Drawn as three explicit segments to avoid backwards arrowhead
MID_Y = 11.55   # mid-point between row 1 bottom (11.875) and row 2 top (11.225)
ax.plot([R1_CXS[2], R1_CXS[2]], [R1_Y - BH/2, MID_Y],
        color=C_PURPLE_EDGE, lw=1.2, solid_capstyle='round')
ax.plot([R1_CXS[2], R2_CXS[0]], [MID_Y, MID_Y],
        color=C_PURPLE_EDGE, lw=1.2, solid_capstyle='round')
arrow(ax, R2_CXS[0], MID_Y, R2_CXS[0], R2_Y + BH/2, C_PURPLE_EDGE)

# ══════════════════════════════════════════════════════════════
# SCP TRANSFER BLOCK   sits cleanly between the two containers
# Training bottom = 9.8
# SCP: centre_y=8.80, h=1.30  → top=9.45, bottom=8.15
# Inference top   = 7.40
# Gap training→SCP  : 9.80 − 9.45 = 0.35  (arrow fills it)
# Gap SCP→inference : 8.15 − 7.40 = 0.75  (arrow fills it)
# ══════════════════════════════════════════════════════════════
SCP_CY = 8.80
SCP_H  = 1.30
SCP_W  = 7.20
SCP_BW = 1.50
SCP_BH = 0.40

ax.add_patch(FancyBboxPatch(
    (T_CX - SCP_W/2, SCP_CY - SCP_H/2), SCP_W, SCP_H,
    boxstyle="round,pad=0.05", linewidth=1.5,
    edgecolor=C_AMBER_EDGE, facecolor=C_AMBER_FILL))

ax.text(T_CX, SCP_CY + 0.12, 'SCP File Transfer',
        ha='center', va='center', fontsize=8.5,
        fontweight='bold', color=C_TEXT_AMBER)
ax.text(T_CX, SCP_CY - 0.18,
        'Transfers artefacts from laptop to /home/sarvodaya/face-auth/ over mobile hotspot',
        ha='center', va='center', fontsize=6.2, color=C_TEXT_AMBER)

# Three file pills inside the block
for px, pl in zip([T_CX - 2.2, T_CX, T_CX + 2.2],
                  ['model.tflite', 'haarcascade.xml', 'main.py']):
    ax.add_patch(FancyBboxPatch(
        (px - SCP_BW/2, SCP_CY + 0.30), SCP_BW, SCP_BH,
        boxstyle="round,pad=0.03", linewidth=0.8,
        edgecolor=C_AMBER_EDGE, facecolor='#FFFAF0'))
    ax.text(px, SCP_CY + 0.30 + SCP_BH/2, pl,
            ha='center', va='center', fontsize=6.4, color=C_TEXT_AMBER)

# Connecting arrows
arrow(ax, T_CX, T_Y,                 T_CX, SCP_CY + SCP_H/2, C_AMBER_EDGE, lw=1.3)
arrow(ax, T_CX, SCP_CY - SCP_H/2,   T_CX, 7.40,              C_AMBER_EDGE, lw=1.3)

# ══════════════════════════════════════════════════════════════
# INFERENCE CONTAINER   y=0.3, h=7.1  →  bottom=0.3, top=7.4
# Container label sits at ~7.27; first box top must be below it
# ══════════════════════════════════════════════════════════════
INF_Y, INF_H = 0.3, 7.1
container(ax, 0.3, INF_Y, 13.4, INF_H, C_TEAL_EDGE,
          'Inference phase — Raspberry Pi 4 Model B · OS Bookworm · ~28 FPS · 32 ms/frame')

BW_I, BH_I = 3.2, 0.82

# Label top ≈ 7.27, text body ends ≈ 6.95
# First box top  = YS_INF[0] + BH_I/2 must be < 6.95  →  YS_INF[0] < 6.54
YS_INF = [6.40, 5.30, 4.20, 3.10, 2.00]   # spacing=1.10, all clear of label

for i, (cy, title, sub) in enumerate(zip(YS_INF,
        ['Picamera2 input',   'Haar Cascade',
         'ROI preparation',   'TFLite classifier', 'Label overlay'],
        ['640×480 · RGB888 · 58 fps', 'frontal face · grayscale',
         'crop · 96×96 · normalise [0,1]', 'ai-edge-litert · 15-frame avg',
         'REAL / AI Generated / UNCERTAIN'])):
    box(ax, T_CX, cy, BW_I, BH_I, C_TEAL_FILL, C_BOX_TEAL, title, sub, C_TEXT_TEAL)
    if i < len(YS_INF) - 1:
        arrow(ax, T_CX, cy - BH_I/2, T_CX, YS_INF[i+1] + BH_I/2, C_TEAL_EDGE)

arrow(ax, T_CX, YS_INF[-1] - BH_I/2, T_CX, 1.40, C_TEAL_EDGE)
ax.text(T_CX, 1.20, 'cv2.imshow() — Pi desktop',
        ha='center', va='center', fontsize=7.5,
        color=C_TEXT_TEAL, style='italic')

# Side branches
box(ax, 10.9, YS_INF[1], 2.4, 0.60,
    C_GRAY_FILL, C_GRAY_EDGE, 'No face → warning', tcolor=C_TEXT_GRAY)
arrow(ax, T_CX + BW_I/2, YS_INF[1], 10.9 - 1.2, YS_INF[1], C_GRAY_EDGE, lw=1.0)

box(ax, 10.9, YS_INF[3], 2.4, 0.82,
    C_GRAY_FILL, C_GRAY_EDGE, 'Motion liveness', 'face motion ≥ 5 px', C_TEXT_GRAY)
arrow(ax, T_CX + BW_I/2, YS_INF[3], 10.9 - 1.2, YS_INF[3], C_GRAY_EDGE, lw=1.0)

# Legend
ax.legend(handles=[
    mpatches.Patch(facecolor=C_PURPLE_FILL, edgecolor=C_BOX_PURPLE, label='Training step'),
    mpatches.Patch(facecolor=C_AMBER_FILL,  edgecolor=C_AMBER_EDGE,  label='SCP transfer'),
    mpatches.Patch(facecolor=C_TEAL_FILL,   edgecolor=C_BOX_TEAL,    label='Inference step'),
    mpatches.Patch(facecolor=C_GRAY_FILL,   edgecolor=C_GRAY_EDGE,   label='Branch / annotation'),
], loc='lower right', fontsize=7.5, framealpha=0.9, edgecolor='#cccccc')

plt.tight_layout()
plt.savefig('system_architecture.pdf', dpi=300, bbox_inches='tight')
plt.savefig('system_architecture.png', dpi=300, bbox_inches='tight')
plt.show()