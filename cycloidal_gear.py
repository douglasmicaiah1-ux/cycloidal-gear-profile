"""
Cycloidal Gear Profile Modification Generator
Second Cycloid Method — Li et al., Applied Sciences 2020
All units: mm  |  Angles: radians internally, degrees in UI
"""

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from scipy.optimize import brentq, minimize_scalar
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import ezdxf

# ── resolution constants ────────────────────────────────────────────────────
_N_SCAN   = 600   # points per half-tooth when scanning for min pressure angle
_N_DISP   = 400   # points per tooth for display
_N_DXF    = 600   # points per tooth for DXF export


# ══════════════════════════════════════════════════════════════════════════════
#  Core mathematics
# ══════════════════════════════════════════════════════════════════════════════

def _S(phi, k1, zc):
    """S(φ) = √(1 + k₁² − 2k₁ cos(zc φ))  [Eq. 2 denominator]."""
    return np.sqrt(np.maximum(1.0 + k1**2 - 2.0*k1*np.cos(zc * phi), 1e-15))


def theoretical_xy(phi, rp, rrp, a, zc):
    """
    Theoretical cycloidal gear profile in coordinate system Sc (Eq. 2).
    Tooth centered at 12 o'clock when phi ≈ 0  →  x(0)=0, y(0)>0.
    """
    zp = zc + 1
    k1 = a * zp / rp
    S  = _S(phi, k1, zc)
    f  = rrp / S                          # rrp/S  shorthand
    x  = (rp - f)*np.sin(phi)    - (a - k1*f)*np.sin(zp*phi)
    y  = (rp - f)*np.cos(phi)    - (a - k1*f)*np.cos(zp*phi)
    return x, y


def _normal_xy(phi, k1, zc):
    """Unit normal direction nc(φ) (Eq. 3)."""
    zp = zc + 1
    S  = _S(phi, k1, zc)
    nx = (k1*np.sin(zp*phi) - np.sin(phi)) / S
    ny = (-k1*np.cos(zp*phi) + np.cos(phi)) / S
    return nx, ny


def pressure_angle_rad(phi, rp, rrp, a, zc):
    """Pressure angle α(φ) in radians (Eq. 5)."""
    zp = zc + 1
    k1 = a * zp / rp
    x, y   = theoretical_xy(phi, rp, rrp, a, zc)
    nx, ny = _normal_xy(phi, k1, zc)
    r  = np.maximum(np.hypot(x, y), 1e-15)
    # velocity direction: (y/r, -x/r);  dot with n
    dot = np.abs((y*nx - x*ny) / r)
    return np.arccos(np.clip(dot, 0.0, 1.0))


def find_reference_point(rp, rrp, a, zc, n=_N_SCAN):
    """
    Locate the minimum-pressure-angle point on one tooth flank.

    Returns
    -------
    phi0      : parametric angle of reference point A (rad)
    alpha0    : minimum pressure angle (rad)
    alpha_max : maximum pressure angle on the tooth (rad)
    """
    # Scan positive flank [0, π/zc]; tooth is symmetric so flank is sufficient
    phi   = np.linspace(0.0, np.pi / zc, n)
    alpha = pressure_angle_rad(phi, rp, rrp, a, zc)
    idx   = int(np.argmin(alpha))

    # Refine with bounded minimisation
    lo = phi[max(0, idx - 1)]
    hi = phi[min(n - 1, idx + 1)]
    res   = minimize_scalar(
        lambda p: float(pressure_angle_rad(np.array([p]), rp, rrp, a, zc)[0]),
        bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}
    )
    phi0   = float(res.x)
    alpha0 = float(pressure_angle_rad(np.array([phi0]), rp, rrp, a, zc))

    # alpha_max = pressure angle at tooth tip (phi=0) and tooth edge (phi=pi/zc)
    a_tip  = float(pressure_angle_rad(np.array([0.0]),        rp, rrp, a, zc))
    a_edge = float(pressure_angle_rad(np.array([np.pi / zc]), rp, rrp, a, zc))
    alpha_max = max(a_tip, a_edge)

    return phi0, alpha0, alpha_max


def delta_L(phi, rp, rrp, a, zc, L_min, L_max, phi0, alpha0, alpha_max):
    """
    Modification ΔL(φ) — second cycloid method (Eq. 9).

    At reference point A (α = α₀):  ΔL = L_min  (exact)
    At tooth tip/root   (α = α_max): ΔL = L_max  (exact)
    """
    alpha = pressure_angle_rad(phi, rp, rrp, a, zc)
    span  = alpha_max - alpha0
    t     = np.clip((alpha - alpha0) / span, 0.0, 1.0) if span > 1e-12 \
            else np.zeros_like(alpha)
    return (L_max - L_min) / 2.0 * (1.0 - np.cos(t * np.pi)) + L_min


def modified_xy(phi, rp, rrp, a, zc, L_min, L_max, phi0, alpha0, alpha_max):
    """
    Modified tooth profile (Eq. 4): replace rrp → rrp + ΔL, applied in the
    normal direction.  L_min is matched exactly at the reference point.
    """
    zp   = zc + 1
    k1   = a * zp / rp
    dL   = delta_L(phi, rp, rrp, a, zc, L_min, L_max, phi0, alpha0, alpha_max)
    reff = (rrp + dL) / _S(phi, k1, zc)
    x    = (rp - reff)*np.sin(phi)    - (a - k1*reff)*np.sin(zp*phi)
    y    = (rp - reff)*np.cos(phi)    - (a - k1*reff)*np.cos(zp*phi)
    return x, y


# ══════════════════════════════════════════════════════════════════════════════
#  Solvers
# ══════════════════════════════════════════════════════════════════════════════

def _ref_fast(rp, rrp, a, zc):
    """Lightweight find_reference_point for use inside solver loops."""
    return find_reference_point(rp, rrp, a, zc, n=200)


def solve_a(rp, rrp, zc, desired_alpha_deg):
    """
    Find eccentricity 'a' (rounded to 2 d.p.) such that the minimum
    pressure angle on the theoretical profile equals desired_alpha_deg.
    """
    target = np.radians(desired_alpha_deg)
    zp     = zc + 1
    a_lo, a_hi = 0.005 * rp / zp, 0.97 * rp / zp

    def f(a_):
        _, alpha0, _ = _ref_fast(rp, rrp, a_, zc)
        return alpha0 - target

    try:
        if f(a_lo) * f(a_hi) > 0:
            return None
        return round(brentq(f, a_lo, a_hi, xtol=1e-7), 2)
    except Exception:
        return None


def solve_rrp_auto(rp, a, zc):
    """
    Find r_rp such that the chord tooth-thickness at the reference point
    equals r_rp  (balances cycloidal-tooth and pin strength).

    Chord thickness at reference point A = 2|x(phi0)| because the tooth
    is symmetric and phi0 is on the positive flank (x > 0 there).

    Returns None if no solution exists in range (e.g. large gears where
    tooth thickness always exceeds any practical rrp value).
    """
    hi = min(rp * 0.45, max(rp - a * (zc + 1) - 0.1, 0.1))

    def f(rrp_):
        phi0, _, _ = _ref_fast(rp, rrp_, a, zc)
        xv, _ = theoretical_xy(np.array([phi0]), rp, rrp_, a, zc)
        return 2.0 * abs(float(xv[0])) - rrp_

    try:
        f_lo = f(0.05)
        f_hi = f(hi)
        if f_lo * f_hi > 0:
            return None   # no sign change — tooth always thicker or always thinner
        return brentq(f, 0.05, hi, xtol=1e-8)
    except Exception:
        return None


def solve_coupled_a_rrp(rp, zc, desired_alpha_deg):
    """
    Simultaneously determine (a, r_rp) when auto r_rp is selected.
    Outer root-finding on 'a'; inner root-finding for r_rp at each 'a'.
    """
    target = np.radians(desired_alpha_deg)
    zp     = zc + 1
    a_lo, a_hi = 0.005 * rp / zp, 0.95 * rp / zp

    def outer(a_):
        rrp_ = solve_rrp_auto(rp, a_, zc)
        if rrp_ is None:
            return 1e6
        _, alpha0, _ = _ref_fast(rp, rrp_, a_, zc)
        return alpha0 - target

    try:
        if outer(a_lo) * outer(a_hi) > 0:
            return None, None
        a_sol   = brentq(outer, a_lo, a_hi, xtol=1e-5)
        rrp_sol = solve_rrp_auto(rp, a_sol, zc)
        return round(a_sol, 2), rrp_sol
    except Exception:
        return None, None


# ══════════════════════════════════════════════════════════════════════════════
#  DXF export
# ══════════════════════════════════════════════════════════════════════════════

def _full_phi(zc, n_per_tooth):
    """
    φ array covering all zc teeth of the gear exactly once.
    Tooth 0 is centred at φ=0 (12 o'clock).  Array spans
    [−π/zc, 2π − π/zc) so close=True in ezdxf seals the loop.
    """
    span  = 2.0 * np.pi / zc
    parts = []
    for i in range(zc):
        c   = i * span
        phi = np.linspace(c - np.pi/zc, c + np.pi/zc, n_per_tooth,
                          endpoint=False)
        parts.append(phi)
    return np.concatenate(parts)


def export_dxf(path, rp, rrp, a, zc, L_min, L_max, phi0, alpha0, alpha_max):
    """Write the full modified gear outline as a closed LWPOLYLINE in a DXF."""
    phi = _full_phi(zc, _N_DXF)
    xm, ym = modified_xy(phi, rp, rrp, a, zc, L_min, L_max,
                         phi0, alpha0, alpha_max)

    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4          # millimetres
    msp = doc.modelspace()

    pts = list(zip(xm.tolist(), ym.tolist()))
    msp.add_lwpolyline(pts, close=True,
                       dxfattribs={"layer": "GEAR_PROFILE", "color": 1})
    msp.add_point((0.0, 0.0), dxfattribs={"layer": "CENTER", "color": 7})

    doc.saveas(path)


# ══════════════════════════════════════════════════════════════════════════════
#  GUI
# ══════════════════════════════════════════════════════════════════════════════

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Cycloidal Gear Profile Generator")
        self.resizable(True, True)
        self._result = None
        self._build_ui()

    # ── layout ────────────────────────────────────────────────────────────────

    def _build_ui(self):
        ctrl = ttk.Frame(self, padding=12)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)

        plot_frame = ttk.Frame(self)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # ── inputs ────────────────────────────────────────────────────────
        fields = [
            ("Roller position  rp  (mm):",          "rp",        "82.0"),
            ("Cycloidal teeth  zc:",                 "zc",        "39"),
            ("L_min  (mm):",                         "L_min",     "0.0050"),
            ("L_max  (mm):",                         "L_max",     "0.0200"),
            ("Desired min pressure angle (°):",      "alpha_des", "42.0"),
        ]
        self.vars = {}
        for row, (lbl, key, dflt) in enumerate(fields):
            ttk.Label(ctrl, text=lbl).grid(row=row, column=0, sticky=tk.W, pady=3)
            v = tk.StringVar(value=dflt)
            self.vars[key] = v
            ttk.Entry(ctrl, textvariable=v, width=13).grid(row=row, column=1,
                                                            pady=3, padx=(4, 0))

        r = len(fields)

        # ── computed 'a' display ──────────────────────────────────────────
        ttk.Label(ctrl, text="Eccentricity  a  (mm):").grid(
            row=r, column=0, sticky=tk.W, pady=3)
        self.a_display = tk.StringVar(value="—")
        ttk.Label(ctrl, textvariable=self.a_display, foreground="steelblue",
                  font=("", 10, "bold")).grid(row=r, column=1, sticky=tk.W)
        r += 1

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).grid(
            row=r, columnspan=2, sticky=tk.EW, pady=8)
        r += 1

        # ── r_rp radio group ─────────────────────────────────────────────
        self.rrp_mode = tk.StringVar(value="manual")

        ttk.Radiobutton(ctrl, text="Manual  r_rp  (mm):",
                        variable=self.rrp_mode, value="manual",
                        command=self._toggle_rrp).grid(
            row=r, column=0, sticky=tk.W)
        self.rrp_var   = tk.StringVar(value="3.5")
        self.rrp_entry = ttk.Entry(ctrl, textvariable=self.rrp_var, width=13)
        self.rrp_entry.grid(row=r, column=1, pady=3, padx=(4, 0))
        r += 1

        ttk.Radiobutton(ctrl,
                        text="Auto  r_rp  (tooth thickness = r_rp):",
                        variable=self.rrp_mode, value="auto",
                        command=self._toggle_rrp).grid(
            row=r, column=0, columnspan=2, sticky=tk.W)
        r += 1

        self.rrp_auto_text = tk.StringVar(value="Computed  r_rp: —")
        ttk.Label(ctrl, textvariable=self.rrp_auto_text,
                  foreground="steelblue").grid(
            row=r, column=0, columnspan=2, sticky=tk.W)
        r += 1

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).grid(
            row=r, columnspan=2, sticky=tk.EW, pady=8)
        r += 1

        # ── buttons ───────────────────────────────────────────────────────
        ttk.Button(ctrl, text="Compute", command=self._compute).grid(
            row=r, column=0, columnspan=2, sticky=tk.EW, pady=4)
        r += 1
        ttk.Button(ctrl, text="Export DXF (full gear)", command=self._export).grid(
            row=r, column=0, columnspan=2, sticky=tk.EW, pady=4)
        r += 1

        # ── status ────────────────────────────────────────────────────────
        self.status = tk.StringVar(value="Enter parameters and click Compute.")
        ttk.Label(ctrl, textvariable=self.status, wraplength=230,
                  foreground="gray", justify=tk.LEFT).grid(
            row=r, column=0, columnspan=2, sticky=tk.W, pady=8)

        # ── matplotlib canvas ─────────────────────────────────────────────
        self.fig    = Figure(figsize=(7, 7), tight_layout=True)
        self.ax     = self.fig.add_subplot(111, aspect="equal")
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._draw_placeholder()

    def _draw_placeholder(self):
        self.ax.text(0.5, 0.5, "Compute to view tooth profiles",
                     ha="center", va="center", transform=self.ax.transAxes,
                     color="gray", fontsize=13)
        self.ax.set_title("Cycloidal Tooth Profile — 12 o'clock position")
        self.canvas.draw()

    def _toggle_rrp(self):
        state = tk.NORMAL if self.rrp_mode.get() == "manual" else tk.DISABLED
        self.rrp_entry.config(state=state)

    # ── parameter parsing ─────────────────────────────────────────────────────

    def _parse(self):
        try:
            rp        = float(self.vars["rp"].get())
            zc        = int(self.vars["zc"].get())
            L_min     = float(self.vars["L_min"].get())
            L_max     = float(self.vars["L_max"].get())
            alpha_des = float(self.vars["alpha_des"].get())
        except ValueError as exc:
            messagebox.showerror("Input error", str(exc))
            return None
        errors = []
        if rp <= 0:
            errors.append("rp must be > 0")
        if zc < 2:
            errors.append("zc must be ≥ 2")
        if not (0 < L_min < L_max):
            errors.append("Require 0 < L_min < L_max")
        if not (0 < alpha_des < 90):
            errors.append("Pressure angle must be between 0° and 90°")
        if errors:
            messagebox.showerror("Input error", "\n".join(errors))
            return None
        return rp, zc, L_min, L_max, alpha_des

    # ── compute ───────────────────────────────────────────────────────────────

    def _compute(self):
        params = self._parse()
        if params is None:
            return
        rp, zc, L_min, L_max, alpha_des = params

        self.status.set("Solving… (may take a few seconds)")
        self.update_idletasks()

        # ── solve for a and rrp ───────────────────────────────────────────
        if self.rrp_mode.get() == "auto":
            a, rrp = solve_coupled_a_rrp(rp, zc, alpha_des)
            if a is None or rrp is None:
                messagebox.showerror(
                    "Solver error",
                    "Could not find a valid (a, r_rp) pair for these parameters.\n"
                    "Try adjusting the desired pressure angle.")
                self.status.set("Solver failed.")
                return
            self.rrp_auto_text.set(f"Computed  r_rp: {rrp:.4f} mm")
        else:
            try:
                rrp = float(self.rrp_var.get())
            except ValueError:
                messagebox.showerror("Input error", "Invalid r_rp value")
                return
            if rrp <= 0:
                messagebox.showerror("Input error", "r_rp must be > 0")
                return
            a = solve_a(rp, rrp, zc, alpha_des)
            if a is None:
                messagebox.showerror(
                    "Solver error",
                    "Could not find eccentricity 'a' for the desired pressure angle.\n"
                    "Try a different angle or check that rp and rrp are reasonable.")
                self.status.set("Solver failed.")
                return
            self.rrp_auto_text.set("Computed  r_rp: —")

        self.a_display.set(f"{a:.2f} mm")

        # ── high-precision reference point ────────────────────────────────
        phi0, alpha0, alpha_max = find_reference_point(rp, rrp, a, zc)

        # ── build single-tooth display curves ────────────────────────────
        phi_t = np.linspace(-np.pi / zc, np.pi / zc, _N_DISP)
        xth, yth = theoretical_xy(phi_t, rp, rrp, a, zc)
        xmd, ymd = modified_xy(phi_t, rp, rrp, a, zc,
                                L_min, L_max, phi0, alpha0, alpha_max)

        # Verify: ΔL at reference point must equal L_min exactly
        dL_check = float(delta_L(
            np.array([phi0]), rp, rrp, a, zc,
            L_min, L_max, phi0, alpha0, alpha_max)[0])

        self._result = dict(rp=rp, rrp=rrp, a=a, zc=zc,
                            L_min=L_min, L_max=L_max,
                            phi0=phi0, alpha0=alpha0, alpha_max=alpha_max)

        # ── update plot ───────────────────────────────────────────────────
        self.ax.cla()
        self.ax.set_aspect("equal")

        self.ax.plot(xth, yth, color="royalblue", lw=1.8,
                     label="Theoretical profile")
        self.ax.plot(xmd, ymd, color="crimson",   lw=1.8,
                     label="Modified profile  (2nd cycloid)")

        xr, yr = theoretical_xy(np.array([phi0]), rp, rrp, a, zc)
        self.ax.plot(float(xr), float(yr), "go", ms=7,
                     label=f"Ref. point A   α₀ = {np.degrees(alpha0):.4f}°")
        self.ax.plot(0, 0, "k+", ms=10, mew=1.5, label="Gear centre")

        self.ax.set_xlabel("x  (mm)")
        self.ax.set_ylabel("y  (mm)")
        self.ax.set_title(
            f"Single tooth — 12 o'clock\n"
            f"a = {a:.2f} mm    r_rp = {rrp:.4f} mm    "
            f"zc = {zc}    zp = {zc+1}")
        self.ax.legend(fontsize=8, loc="lower left")
        self.ax.grid(True, alpha=0.3)
        self.canvas.draw()

        self.status.set(
            f"Computed successfully.\n\n"
            f"a         = {a:.2f} mm\n"
            f"r_rp      = {rrp:.4f} mm\n"
            f"α_min     = {np.degrees(alpha0):.4f}°\n"
            f"ΔL @ ref  = {dL_check:.4f} mm  ✓\n"
            f"(should equal L_min = {L_min:.4f} mm)"
        )

    # ── export ────────────────────────────────────────────────────────────────

    def _export(self):
        if self._result is None:
            messagebox.showwarning("No data", "Compute the profile first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".dxf",
            filetypes=[("DXF files", "*.dxf"), ("All files", "*.*")],
            title="Save full gear DXF")
        if not path:
            return

        self.status.set("Exporting DXF…")
        self.update_idletasks()
        try:
            r = self._result
            export_dxf(path,
                       r["rp"], r["rrp"], r["a"], r["zc"],
                       r["L_min"], r["L_max"],
                       r["phi0"], r["alpha0"], r["alpha_max"])
            self.status.set(f"Exported:\n{path}")
            messagebox.showinfo(
                "Export complete",
                f"DXF saved to:\n{path}\n\n"
                "To use in SolidWorks:\n"
                "  File → Open → select the .dxf file\n"
                "  Choose 'Import to a new part as a 2D sketch'\n"
                "  Then use Features → Extruded Boss/Base")
        except Exception as exc:
            messagebox.showerror("Export error", str(exc))
            self.status.set(f"Export error: {exc}")


# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = App()
    app.mainloop()
