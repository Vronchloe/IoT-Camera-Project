import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle

fig, ax = plt.subplots(figsize=(13, 9))
ax.set_xlim(0, 13); ax.set_ylim(0, 9); ax.axis('off')

C_TEAL_F='#E1F5EE'; C_TEAL_E='#0F6E56'
C_GREEN_F='#EAF3DE'; C_GREEN_E='#3B6D11'
C_PURPLE_F='#EEEDFE'; C_PURPLE_E='#534AB7'
C_AMBER_F='#FAEEDA'; C_AMBER_E='#C17A20'
C_GRAY_F='#E8E6DF';  C_GRAY_E='#888780'   # slightly darker gray so it shows on teal
C_BLUE_RIBBON='#3B82C4'
TX_TEAL='#085041'; TX_GREEN='#27500A'
TX_AMBER='#633806'; TX_GRAY='#444441'; TX_PURPLE='#3C3489'

def rect(cx, cy, w, h, fill, edge, lw=0.7, ls='-', rx=0.08):
    ax.add_patch(FancyBboxPatch(
        (cx-w/2, cy-h/2), w, h,
        boxstyle=f"round,pad={rx}", lw=lw,
        edgecolor=edge, facecolor=fill, linestyle=ls))

def label(x, y, txt, size=7.0, color=TX_GRAY, bold=False, ha='center', va='center'):
    ax.text(x, y, txt, ha=ha, va=va, fontsize=size,
            fontweight='bold' if bold else 'normal', color=color)

# ── Pi 4B board (large, realistic proportions) ───────────────────────────────
PI_L=0.9; PI_R=11.6; PI_B=1.2; PI_T=6.0
PI_W=PI_R-PI_L; PI_H=PI_T-PI_B
PI_CX=(PI_L+PI_R)/2; PI_CY=(PI_B+PI_T)/2

ax.add_patch(FancyBboxPatch(
    (PI_L, PI_B), PI_W, PI_H,
    boxstyle="round,pad=0.08", lw=1.2,
    edgecolor=C_GREEN_E, facecolor=C_GREEN_F, linestyle='--'))
label(PI_CX-0.8, PI_B+0.38, 'Raspberry Pi 4 Model B', 8.0, TX_GREEN, bold=True)

# ── BCM2711 SoC ───────────────────────────────────────────────────────────────
rect(PI_CX+0.6, PI_CY+0.40, 2.00, 1.00, C_GRAY_F, C_GRAY_E)
label(PI_CX+0.6, PI_CY+0.65, 'BCM2711 SoC', 7.5, TX_GRAY, bold=True)
label(PI_CX+0.6, PI_CY+0.25, '4× Cortex-A72 · 1.8 GHz', 6.5, TX_GRAY)

# ── LPDDR4 RAM ────────────────────────────────────────────────────────────────
rect(PI_CX+0.6, PI_CY-0.80, 1.60, 0.60, C_GRAY_F, C_GRAY_E)
label(PI_CX+0.6, PI_CY-0.68, 'LPDDR4 SDRAM', 7.0, TX_GRAY, bold=True)
label(PI_CX+0.6, PI_CY-0.92, '4 GB', 6.5, TX_GRAY)

# ── Top-edge ports (labelled) ─────────────────────────────────────────────────
PORT_H = 0.32; CX_CSI = 5.5   # CSI centered under camera

for cx, pw, fc, ec, name in [
    (1.80, 0.38, C_GRAY_F, C_GRAY_E, 'USB-C'),
    (2.68, 0.36, C_GRAY_F, C_GRAY_E, 'HDMI 0'),
    (3.28, 0.36, C_GRAY_F, C_GRAY_E, 'HDMI 1'),
    (CX_CSI, 0.70, C_AMBER_F, C_AMBER_E, 'Camera CSI'),
    (7.40, 0.30, C_GRAY_F, C_GRAY_E, 'Audio'),
]:
    fc_ = C_AMBER_F if name == 'Camera CSI' else fc
    ec_ = C_AMBER_E if name == 'Camera CSI' else ec
    tc_ = TX_AMBER  if name == 'Camera CSI' else TX_GRAY
    ax.add_patch(FancyBboxPatch(
        (cx-pw/2, PI_T), pw, PORT_H,
        boxstyle="round,pad=0.02", lw=0.8, edgecolor=ec_, facecolor=fc_))
    ax.text(cx, PI_T + PORT_H/2, name, ha='center', va='center',
            fontsize=5.8 if name=='Camera CSI' else 5.5,
            fontweight='bold', color=tc_)

# ── Left edge: 40-pin GPIO header ────────────────────────────────────────────
ax.add_patch(FancyBboxPatch(
    (PI_L-0.30, PI_B+0.70), 0.30, 2.00,
    boxstyle="round,pad=0.02", lw=0.6,
    edgecolor=C_PURPLE_E, facecolor=C_PURPLE_F))
label(PI_L-0.48, PI_B+1.70, '40-pin\nGPIO', 6.5, TX_PURPLE, bold=True)

# ── Right edge: USB + Ethernet ────────────────────────────────────────────────
for cy, ph, name in [
    (PI_T-0.42, 0.70, 'USB 3.0 ×2'),
    (PI_T-1.28, 0.70, 'USB 2.0 ×2'),
    (PI_T-2.18, 0.54, 'Gigabit Ethernet'),
]:
    ax.add_patch(FancyBboxPatch(
        (PI_R, cy-ph), 0.38, ph,
        boxstyle="round,pad=0.02", lw=0.6,
        edgecolor=C_GRAY_E, facecolor=C_GRAY_F))
    ax.plot([PI_R+0.38, PI_R+0.48], [cy-ph/2, cy-ph/2], color=C_GRAY_E, lw=0.7)
    label(PI_R+0.52, cy-ph/2, name, 6.5, TX_GRAY, ha='left')

# ── MicroSD slot ──────────────────────────────────────────────────────────────
ax.add_patch(FancyBboxPatch(
    (PI_CX-0.55, PI_B-0.18), 1.10, 0.18,
    boxstyle="round,pad=0.02", lw=0.5,
    edgecolor=C_GRAY_E, facecolor=C_GRAY_F))
label(PI_CX, PI_B-0.30, 'MicroSD', 6.5, TX_GRAY)

# ── Camera module v1 (proportionally small) ───────────────────────────────────
CAM_W=2.20; CAM_H=1.0; CAM_CX=CX_CSI; CAM_CY=8.15

# PCB board (teal)
ax.add_patch(FancyBboxPatch(
    (CAM_CX-CAM_W/2, CAM_CY-CAM_H/2), CAM_W, CAM_H,
    boxstyle="round,pad=0.05", lw=0.8,
    edgecolor=C_TEAL_E, facecolor=C_TEAL_F))
label(CAM_CX, CAM_CY+0.25, 'Camera module v1', 7.5, TX_TEAL, bold=True)
label(CAM_CX, CAM_CY+0.07, 'OV5647 · 5 MP · CSI-2', 6.5, TX_TEAL)

# Sensor mount area (visually distinct darker gray on teal background)
ax.add_patch(FancyBboxPatch(
    (CAM_CX-0.30, CAM_CY-0.38), 0.60, 0.44,
    boxstyle="round,pad=0.02", lw=0.6,
    edgecolor=C_GRAY_E, facecolor='#D8D6CF'))  # darker than teal to be visible

# Lens rings
ax.add_patch(Circle((CAM_CX, CAM_CY-0.16), 0.16, fill=False, ec='#555', lw=0.9))
ax.add_patch(Circle((CAM_CX, CAM_CY-0.16), 0.09, fill=False, ec='#555', lw=0.6))
ax.add_patch(Circle((CAM_CX, CAM_CY-0.16), 0.03, color='#333'))

# CSI flex connector tab (amber, bottom of camera PCB)
CSI_TAB_Y_BOT = CAM_CY - CAM_H/2 - 0.14
ax.add_patch(FancyBboxPatch(
    (CAM_CX-0.40, CSI_TAB_Y_BOT), 0.80, 0.14,
    boxstyle="round,pad=0.02", lw=0.6,
    edgecolor=C_AMBER_E, facecolor=C_AMBER_F))

# ── Ribbon cable (terminates exactly at Pi CSI port) ─────────────────────────
RIB_Y_TOP = CSI_TAB_Y_BOT          # camera CSI tab bottom
RIB_Y_BOT = PI_T                   # Pi CSI port top — directly connects
RIB_X_GRAY = CAM_CX - 0.10         # gray stripe (away from USB)
RIB_X_BLUE = CAM_CX + 0.10         # blue stripe (facing USB side, right)

ax.plot([RIB_X_GRAY, RIB_X_GRAY], [RIB_Y_TOP, RIB_Y_BOT],
        color=C_GRAY_E, lw=2.2, solid_capstyle='round')
ax.plot([RIB_X_BLUE, RIB_X_BLUE], [RIB_Y_TOP, RIB_Y_BOT],
        color=C_BLUE_RIBBON, lw=2.2, solid_capstyle='round')

# Blue side callout
RIB_MID_Y = (RIB_Y_TOP + RIB_Y_BOT) / 2
ax.add_patch(FancyBboxPatch(
    (RIB_X_BLUE+0.12, RIB_MID_Y-0.14), 2.60, 0.28,
    boxstyle="round,pad=0.04", lw=0.7,
    edgecolor=C_AMBER_E, facecolor=C_AMBER_F))
ax.plot(RIB_X_BLUE, RIB_MID_Y, 'o', ms=5, color=C_BLUE_RIBBON, zorder=5)
ax.plot([RIB_X_BLUE, RIB_X_BLUE+0.12], [RIB_MID_Y, RIB_MID_Y],
        color=C_BLUE_RIBBON, lw=0.8)
label(RIB_X_BLUE+1.42, RIB_MID_Y,
      'Blue stripe faces USB ports', 6.8, TX_AMBER)

plt.tight_layout()
plt.savefig('hardware_diagram.pdf', dpi=300, bbox_inches='tight')
plt.savefig('hardware_diagram.png', dpi=300, bbox_inches='tight')
plt.show()