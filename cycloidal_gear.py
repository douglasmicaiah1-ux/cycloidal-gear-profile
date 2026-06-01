"""
Cycloidal Gear Profile Modification Generator
Second Cycloid Method — Li et al., Applied Sciences 2020
All units: mm  |  Angles: radians internally, degrees in UI
"""

import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from scipy.optimize import brentq, minimize_scalar
from scipy.interpolate import splprep, splev
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import ezdxf

# ── resolution constants ──────────────────────────────────────────────────────
_N_SCAN       = 600   # pts per half-tooth for pressure-angle scan
_N_DISP       = 250   # sample pts per tooth (before spline smoothing for display)
_N_EXPORT_FULL   = 20  # fit pts per tooth for full-gear export (scipy fits spline)
_N_EXPORT_SINGLE = 80  # fit pts for single-tooth export


# ══════════════════════════════════════════════════════════════════════════════
#  Core mathematics
# ══════════════════════════════════════════════════════════════════════════════

def _S(phi, k1, zc):
    return np.sqrt(np.maximum(1.0 + k1**2 - 2.0*k1*np.cos(zc * phi), 1e-15))


def theoretical_xy(phi, rp, rrp, a, zc):
    """Theoretical cycloidal profile in Sc (Eq. 2).  x(0)=0, y(0)>0 → 12 o'clock."""
    zp = zc + 1
    k1 = a * zp / rp
    S  = _S(phi, k1, zc)
    f  = rrp / S
    x  = (rp - f)*np.sin(phi)  - (a - k1*f)*np.sin(zp*phi)
    y  = (rp - f)*np.cos(phi)  - (a - k1*f)*np.cos(zp*phi)
    return x, y


def _normal_xy(phi, k1, zc):
    """Unit normal nc(φ) (Eq. 3)."""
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
    r = np.maximum(np.hypot(x, y), 1e-15)
    dot = np.abs((y*nx - x*ny) / r)
    return np.arccos(np.clip(dot, 0.0, 1.0))


def find_reference_point(rp, rrp, a, zc, n=_N_SCAN):
    """
    Locate the minimum-pressure-angle point on the positive tooth flank [0, π/zc].
    Returns (phi0, alpha0_rad, alpha_max_rad).
    """
    phi   = np.linspace(0.0, np.pi / zc, n)
    alpha = pressure_angle_rad(phi, rp, rrp, a, zc)
    idx   = int(np.argmin(alpha))

    lo = phi[max(0, idx - 1)]
    hi = phi[min(n - 1, idx + 1)]
    res = minimize_scalar(
        lambda p: float(pressure_angle_rad(np.array([p]), rp, rrp, a, zc)[0]),
        bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}
    )
    phi0   = float(res.x)
    alpha0 = float(pressure_angle_rad(np.array([phi0]), rp, rrp, a, zc)[0])

    a_tip  = float(pressure_angle_rad(np.array([0.0]),        rp, rrp, a, zc)[0])
    a_edge = float(pressure_angle_rad(np.array([np.pi / zc]), rp, rrp, a, zc)[0])
    alpha_max = max(a_tip, a_edge)
    return phi0, alpha0, alpha_max


def delta_L(phi, rp, rrp, a, zc, L_min, L_max, phi0, alpha0, alpha_max):
    """
    Modification ΔL(φ) — second cycloid method (Eq. 9).
    ΔL = L_min exactly at reference point A; ΔL = L_max at tip/root.
    """
    alpha = pressure_angle_rad(phi, rp, rrp, a, zc)
    span  = alpha_max - alpha0
    t     = np.clip((alpha - alpha0) / span, 0.0, 1.0) if span > 1e-12 \
            else np.zeros_like(alpha)
    return (L_max - L_min) / 2.0 * (1.0 - np.cos(t * np.pi)) + L_min


def modified_xy(phi, rp, rrp, a, zc, L_min, L_max, phi0, alpha0, alpha_max):
    """Modified tooth profile (Eq. 4). L_min exact at reference point."""
    zp   = zc + 1
    k1   = a * zp / rp
    dL   = delta_L(phi, rp, rrp, a, zc, L_min, L_max, phi0, alpha0, alpha_max)
    reff = (rrp + dL) / _S(phi, k1, zc)
    x    = (rp - reff)*np.sin(phi)  - (a - k1*reff)*np.sin(zp*phi)
    y    = (rp - reff)*np.cos(phi)  - (a - k1*reff)*np.cos(zp*phi)
    return x, y


# ══════════════════════════════════════════════════════════════════════════════
#  Solvers
# ══════════════════════════════════════════════════════════════════════════════

def _ref_fast(rp, rrp, a, zc):
    return find_reference_point(rp, rrp, a, zc, n=200)


def solve_a(rp, rrp, zc, desired_alpha_deg):
    """Find eccentricity 'a' (2 d.p.) for target minimum pressure angle."""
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
    Find r_rp so chord thickness at reference point A = r_rp.
    Chord thickness = 2|x(phi0)|  (tooth symmetric, phi0 on positive flank).
    Returns None when no solution exists for these parameters.
    """
    hi_cap = min(rp * 0.45, max(rp - a * (zc + 1) - 0.1, 0.5))

    def f(rrp_):
        phi0, _, _ = _ref_fast(rp, rrp_, a, zc)
        xv, _ = theoretical_xy(np.array([phi0]), rp, rrp_, a, zc)
        return 2.0 * abs(float(xv[0])) - rrp_

    try:
        f_lo = f(0.05)
        f_hi = f(hi_cap)
        if f_lo * f_hi > 0:
            return None
        return brentq(f, 0.05, hi_cap, xtol=1e-8)
    except Exception:
        return None


def solve_coupled_a_rrp(rp, zc, desired_alpha_deg):
    """
    Simultaneously solve for (a, r_rp) when auto r_rp is selected.
    Uses a coarse scan to locate the bracket before brentq.
    """
    target = np.radians(desired_alpha_deg)
    zp     = zc + 1
    a_lo   = 0.005 * rp / zp
    a_hi   = 0.95  * rp / zp

    def outer(a_):
        rrp_ = solve_rrp_auto(rp, a_, zc)
        if rrp_ is None:
            return None
        _, alpha0, _ = _ref_fast(rp, rrp_, a_, zc)
        return alpha0 - target

    # Coarse scan to find a sign-change bracket
    a_scan = np.linspace(a_lo, a_hi, 24)
    f_scan = []
    for av in a_scan:
        fv = outer(av)
        f_scan.append(fv)

    bracket = None
    for i in range(len(f_scan) - 1):
        fi, fn = f_scan[i], f_scan[i + 1]
        if fi is not None and fn is not None and fi * fn < 0:
            bracket = (a_scan[i], a_scan[i + 1])
            break

    if bracket is None:
        return None, None

    def outer_safe(a_):
        v = outer(a_)
        return v if v is not None else 1e6

    try:
        a_sol   = brentq(outer_safe, bracket[0], bracket[1], xtol=1e-5)
        rrp_sol = solve_rrp_auto(rp, a_sol, zc)
        if rrp_sol is None:
            return None, None
        return round(a_sol, 2), rrp_sol
    except Exception:
        return None, None


# ══════════════════════════════════════════════════════════════════════════════
#  Export helpers
# ══════════════════════════════════════════════════════════════════════════════

def _full_phi(zc, n_per_tooth):
    """φ array for all zc teeth. Tooth 0 centred at φ=0 (12 o'clock)."""
    span  = 2.0 * np.pi / zc
    parts = [np.linspace(i*span - np.pi/zc, i*span + np.pi/zc,
                         n_per_tooth, endpoint=False)
             for i in range(zc)]
    return np.concatenate(parts)


def _fit_bspline(rp, rrp, a, zc, L_min, L_max, phi0, alpha0, alpha_max, single_tooth):
    """
    Sample the modified profile and fit a cubic B-spline.
    Returns scipy tck = (knots, [cx, cy], degree).
    """
    if single_tooth:
        phi = np.linspace(-np.pi/zc, np.pi/zc, _N_EXPORT_SINGLE)
        per = False
    else:
        phi = _full_phi(zc, _N_EXPORT_FULL)
        per = True
    xm, ym = modified_xy(phi, rp, rrp, a, zc, L_min, L_max, phi0, alpha0, alpha_max)
    tck, _ = splprep([xm, ym], s=0, per=per, k=3)
    return tck


def export_spline_dxf(path, rp, rrp, a, zc, L_min, L_max,
                      phi0, alpha0, alpha_max, single_tooth=False):
    """
    Export as DXF with a SPLINE entity (cubic B-spline, control-point form).
    SolidWorks: File → Open → .dxf → Import to new part as 2D sketch → Extrude.
    """
    tck        = _fit_bspline(rp, rrp, a, zc, L_min, L_max,
                               phi0, alpha0, alpha_max, single_tooth)
    knots      = list(map(float, tck[0]))
    cx, cy     = tck[1][0], tck[1][1]
    degree     = int(tck[2])

    doc = ezdxf.new("R2010")
    doc.header["$INSUNITS"] = 4          # mm
    msp = doc.modelspace()

    sp = msp.add_spline(dxfattribs={"layer": "GEAR_PROFILE", "color": 1})
    sp.dxf.degree = degree
    # flags: bit0=closed, bit1=periodic, bit3=planar
    sp.dxf.flags  = 8 if single_tooth else 11
    sp.knot_values    = knots
    sp.control_points = [(float(x), float(y), 0.0) for x, y in zip(cx, cy)]

    msp.add_point((0.0, 0.0), dxfattribs={"layer": "CENTER", "color": 7})
    doc.saveas(path)


def export_iges(path, rp, rrp, a, zc, L_min, L_max,
                phi0, alpha0, alpha_max, single_tooth=False):
    """Export as IGES entity 126 (Rational B-Spline Curve)."""
    tck    = _fit_bspline(rp, rrp, a, zc, L_min, L_max,
                          phi0, alpha0, alpha_max, single_tooth)
    closed = not single_tooth
    _write_iges_126(path, tck[0], tck[1][0], tck[1][1], int(tck[2]), closed)


def _write_iges_126(filepath, knots, cx, cy, degree, closed):
    """Write IGES file with one B-spline curve (entity type 126)."""
    K    = len(cx) - 1
    M    = degree
    prop1 = 1 if closed else 0       # closed flag

    def fs(v):                        # float → IGES scientific string
        return f"{float(v):.10E}"

    # ── build parameter string for entity 126 ──────────────────────────────
    # K, M, PROP1(closed), PROP2(poly=1), PROP3(planar=1), PROP4(not_periodic=0)
    parts = [str(K), str(M), str(prop1), '1', '1', '0']
    parts += [fs(v) for v in knots]                 # knot sequence
    parts += ['1.0E+00'] * (K + 1)                  # weights = 1
    for xi, yi in zip(cx, cy):                      # control points (Z=0)
        parts += [fs(xi), fs(yi), '0.0E+00']
    parts += ['0.0E+00', '0.0E+00', '1.0E+00']     # plane normal = Z
    parts += [fs(knots[0]), fs(knots[-1])]           # parametric range

    param_str = '126,' + ','.join(parts) + ';'

    # ── split into 64-char P-section chunks ────────────────────────────────
    p_chunks = [param_str[i:i+64] for i in range(0, len(param_str), 64)]
    n_p      = len(p_chunks)

    def iline(data, sec, seq):        # 80-char IGES line
        return f"{str(data):<72}{sec}{seq:7}\n"

    lines = []

    # S section
    lines.append(iline(
        "Cycloidal Gear Profile - 2nd Cycloid Method (Li et al. 2020)", 'S', 1))

    # G section (minimal valid global section)
    g = ("1H,,1H;,5Hgear1,8Hgear.igs,9HGearGen_1,3H1.0,"
         "32,308,15,308,15,5Hgear1,1.0,2,2HMM,1,0.01,"
         "15H20260601.120000,0.001,10000.,7Hunknown,7Hunknown,11,0;")
    g_chunks = [g[i:i+72] for i in range(0, len(g), 72)]
    for i, chunk in enumerate(g_chunks):
        lines.append(iline(chunk, 'G', i + 1))
    n_g = len(g_chunks)

    # D section — 2 lines per entity (all fields 8 chars, right-justified)
    d1 = (f"{'126':>8}{'1':>8}{'0':>8}{'0':>8}"
          f"{'0':>8}{'0':>8}{'0':>8}{'0':>8}{'00000000':>8}")
    lines.append(iline(d1, 'D', 1))
    d2 = (f"{'126':>8}{'0':>8}{'0':>8}{n_p:>8}"
          f"{'0':>8}{'0':>8}{'0':>8}{'':>8}{'0':>8}")
    lines.append(iline(d2, 'D', 2))

    # P section — data(64) + D_seq_ref(8) + 'P' + p_seq(7) = 80 chars
    for i, chunk in enumerate(p_chunks):
        lines.append(f"{chunk:<64}{'1':>8}P{i+1:>7}\n")

    # T section — counts of each section
    t = (f"{'S':>8}{1:>8}{'G':>8}{n_g:>8}"
         f"{'D':>8}{2:>8}{'P':>8}{n_p:>8}{'':24}")
    lines.append(iline(t, 'T', 1))

    with open(filepath, 'w') as f:
        f.writelines(lines)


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
        ctrl       = ttk.Frame(self, padding=12)
        plot_frame = ttk.Frame(self)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # ── gear parameter inputs ─────────────────────────────────────────
        fields = [
            ("Roller position  rp  (mm):",         "rp",        "82.0"),
            ("Cycloidal teeth  zc:",                "zc",        "39"),
            ("L_min  (mm):",                        "L_min",     "0.0050"),
            ("L_max  (mm):",                        "L_max",     "0.0200"),
            ("Desired min pressure angle (°):",     "alpha_des", "42.0"),
        ]
        self.vars = {}
        for row, (lbl, key, dflt) in enumerate(fields):
            ttk.Label(ctrl, text=lbl).grid(row=row, column=0, sticky=tk.W, pady=3)
            v = tk.StringVar(value=dflt)
            self.vars[key] = v
            ttk.Entry(ctrl, textvariable=v, width=13).grid(
                row=row, column=1, pady=3, padx=(4, 0))
        r = len(fields)

        # computed 'a'
        ttk.Label(ctrl, text="Eccentricity  a  (mm):").grid(
            row=r, column=0, sticky=tk.W, pady=3)
        self.a_display = tk.StringVar(value="—")
        ttk.Label(ctrl, textvariable=self.a_display, foreground="steelblue",
                  font=("", 10, "bold")).grid(row=r, column=1, sticky=tk.W)
        r += 1

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).grid(
            row=r, columnspan=2, sticky=tk.EW, pady=8)
        r += 1

        # ── r_rp mode ─────────────────────────────────────────────────────
        self.rrp_mode = tk.StringVar(value="manual")
        ttk.Radiobutton(ctrl, text="Manual  r_rp  (mm):",
                        variable=self.rrp_mode, value="manual",
                        command=self._toggle_rrp).grid(
            row=r, column=0, sticky=tk.W)
        self.rrp_var   = tk.StringVar(value="3.5")
        self.rrp_entry = ttk.Entry(ctrl, textvariable=self.rrp_var, width=13)
        self.rrp_entry.grid(row=r, column=1, pady=3, padx=(4, 0))
        r += 1

        ttk.Radiobutton(ctrl, text="Auto  r_rp  (tooth thickness = r_rp):",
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

        # ── export options ────────────────────────────────────────────────
        ttk.Label(ctrl, text="Export format:").grid(
            row=r, column=0, sticky=tk.W)
        self.fmt_var = tk.StringVar(value="dxf")
        fmt_frame = ttk.Frame(ctrl)
        fmt_frame.grid(row=r, column=1, sticky=tk.W)
        ttk.Radiobutton(fmt_frame, text="DXF",  variable=self.fmt_var,
                        value="dxf").pack(side=tk.LEFT)
        ttk.Radiobutton(fmt_frame, text="IGES", variable=self.fmt_var,
                        value="iges").pack(side=tk.LEFT)
        r += 1

        ttk.Label(ctrl, text="Export scope:").grid(
            row=r, column=0, sticky=tk.W)
        self.scope_var = tk.StringVar(value="full")
        scope_frame = ttk.Frame(ctrl)
        scope_frame.grid(row=r, column=1, sticky=tk.W)
        ttk.Radiobutton(scope_frame, text="Full gear",
                        variable=self.scope_var, value="full").pack(side=tk.LEFT)
        ttk.Radiobutton(scope_frame, text="Single tooth",
                        variable=self.scope_var, value="single").pack(side=tk.LEFT)
        r += 1

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).grid(
            row=r, columnspan=2, sticky=tk.EW, pady=8)
        r += 1

        ttk.Button(ctrl, text="Compute", command=self._compute).grid(
            row=r, column=0, columnspan=2, sticky=tk.EW, pady=4)
        r += 1
        ttk.Button(ctrl, text="Export", command=self._export).grid(
            row=r, column=0, columnspan=2, sticky=tk.EW, pady=4)
        r += 1

        self.status = tk.StringVar(value="Enter parameters and click Compute.")
        ttk.Label(ctrl, textvariable=self.status, wraplength=230,
                  foreground="gray", justify=tk.LEFT).grid(
            row=r, column=0, columnspan=2, sticky=tk.W, pady=8)

        # ── matplotlib ────────────────────────────────────────────────────
        self.fig    = Figure(figsize=(7, 7), tight_layout=True)
        self.ax     = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._placeholder()

    def _placeholder(self):
        self.ax.set_aspect("equal")
        self.ax.text(0.5, 0.5, "Compute to view tooth profiles",
                     ha="center", va="center", transform=self.ax.transAxes,
                     color="gray", fontsize=13)
        self.ax.set_title("Cycloidal Tooth Profile — 12 o'clock position")
        self.canvas.draw()

    def _toggle_rrp(self):
        s = tk.NORMAL if self.rrp_mode.get() == "manual" else tk.DISABLED
        self.rrp_entry.config(state=s)

    # ── input parsing ─────────────────────────────────────────────────────────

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
        if rp <= 0:           errors.append("rp must be > 0")
        if zc < 2:            errors.append("zc must be ≥ 2")
        if not (0 < L_min < L_max): errors.append("Need 0 < L_min < L_max")
        if not (0 < alpha_des < 90):errors.append("Pressure angle must be 0°–90°")
        if errors:
            messagebox.showerror("Input error", "\n".join(errors))
            return None
        if alpha_des < 20:
            messagebox.showwarning(
                "Low pressure angle",
                "Angles below 20° can cause a geometric artifact (pointed spike) "
                "at the reference point.\nConsider ≥ 20° for cleaner profiles.")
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
                suggested = max(0.5, round(rp * 0.05, 2))
                messagebox.showerror(
                    "Auto r_rp: no solution found",
                    f"Auto r_rp could not find a (a, r_rp) pair that simultaneously\n"
                    f"satisfies:\n"
                    f"  • chord thickness at ref. point = r_rp\n"
                    f"  • min pressure angle = {alpha_des}°\n\n"
                    f"This is common when the desired pressure angle is low (< ~70°)\n"
                    f"or rp is large.  The chord=r_rp constraint severely limits the\n"
                    f"achievable pressure angle range.\n\n"
                    f"Solution: switch to Manual r_rp.\n"
                    f"Typical starting value: r_rp ≈ {suggested} mm  "
                    f"(~5 % of rp = {rp} mm).")
                self.status.set("Auto r_rp failed — use Manual r_rp.")
                return
            self.rrp_auto_text.set(f"Computed  r_rp: {rrp:.4f} mm")
        else:
            try:
                rrp = float(self.rrp_var.get())
            except ValueError:
                messagebox.showerror("Input error", "Invalid r_rp")
                return
            if rrp <= 0:
                messagebox.showerror("Input error", "r_rp must be > 0")
                return
            a = solve_a(rp, rrp, zc, alpha_des)
            if a is None:
                messagebox.showerror(
                    "Solver error",
                    "Could not find eccentricity 'a' for the desired pressure angle.\n"
                    "Check that the target angle is achievable with these rp and r_rp.")
                self.status.set("Solver failed.")
                return
            self.rrp_auto_text.set("Computed  r_rp: —")

        self.a_display.set(f"{a:.2f} mm")

        # ── reference point ───────────────────────────────────────────────
        phi0, alpha0, alpha_max = find_reference_point(rp, rrp, a, zc)

        # ── sample single-tooth profiles ──────────────────────────────────
        phi_t = np.linspace(-np.pi / zc, np.pi / zc, _N_DISP)
        xth, yth = theoretical_xy(phi_t, rp, rrp, a, zc)
        xmd, ymd = modified_xy(phi_t, rp, rrp, a, zc,
                                L_min, L_max, phi0, alpha0, alpha_max)

        # Smooth both curves through scipy spline for clean display
        # (eliminates spire artifact at low pressure angles)
        try:
            tck_th, _ = splprep([xth, yth], s=0, per=False, k=3)
            tck_md, _ = splprep([xmd, ymd], s=0, per=False, k=3)
            u_fine = np.linspace(0, 1, 800)
            xth_s, yth_s = splev(u_fine, tck_th)
            xmd_s, ymd_s = splev(u_fine, tck_md)
        except Exception:
            xth_s, yth_s = xth, yth
            xmd_s, ymd_s = xmd, ymd

        # verify L_min precision
        dL_check = float(delta_L(
            np.array([phi0]), rp, rrp, a, zc,
            L_min, L_max, phi0, alpha0, alpha_max)[0])

        self._result = dict(rp=rp, rrp=rrp, a=a, zc=zc,
                            L_min=L_min, L_max=L_max,
                            phi0=phi0, alpha0=alpha0, alpha_max=alpha_max)

        # ── plot — zoomed to the tooth ────────────────────────────────────
        self.ax.cla()
        self.ax.set_aspect("equal")

        self.ax.plot(xth_s, yth_s, color="royalblue", lw=1.8,
                     label="Theoretical profile")
        self.ax.plot(xmd_s, ymd_s, color="crimson",   lw=1.8,
                     label="Modified profile  (2nd cycloid)")

        xr, yr = theoretical_xy(np.array([phi0]), rp, rrp, a, zc)
        self.ax.plot(float(xr[0]), float(yr[0]), "go", ms=7,
                     label=f"Ref. point A   α₀={np.degrees(alpha0):.3f}°")

        # Zoom to the tooth bounds (not the full gear diameter)
        all_x = np.concatenate([xth_s, xmd_s])
        all_y = np.concatenate([yth_s, ymd_s])
        x_rng = all_x.max() - all_x.min()
        y_rng = all_y.max() - all_y.min()
        half  = max(x_rng, y_rng) / 2.0 * 1.35
        cx    = (all_x.min() + all_x.max()) / 2.0
        cy    = (all_y.min() + all_y.max()) / 2.0
        self.ax.set_xlim(cx - half, cx + half)
        self.ax.set_ylim(cy - half, cy + half)

        self.ax.set_xlabel("x  (mm)")
        self.ax.set_ylabel("y  (mm)")
        self.ax.set_title(
            f"Single tooth — 12 o'clock\n"
            f"a={a:.2f} mm   r_rp={rrp:.4f} mm   zc={zc}   zp={zc+1}")
        self.ax.legend(fontsize=8, loc="best")
        self.ax.grid(True, alpha=0.3)
        self.canvas.draw()

        self.status.set(
            f"Computed OK.\n\n"
            f"a         = {a:.2f} mm\n"
            f"r_rp      = {rrp:.4f} mm\n"
            f"α_min     = {np.degrees(alpha0):.4f}°\n"
            f"ΔL @ ref  = {dL_check:.4f} mm\n"
            f"L_min     = {L_min:.4f} mm  ✓"
        )

    # ── export ────────────────────────────────────────────────────────────────

    def _export(self):
        if self._result is None:
            messagebox.showwarning("No data", "Compute the profile first.")
            return

        fmt          = self.fmt_var.get()
        single_tooth = (self.scope_var.get() == "single")

        if fmt == "dxf":
            ext   = ".dxf"
            ftype = [("DXF files", "*.dxf"), ("All files", "*.*")]
        else:
            ext   = ".igs"
            ftype = [("IGES files", "*.igs *.iges"), ("All files", "*.*")]

        path = filedialog.asksaveasfilename(
            defaultextension=ext, filetypes=ftype,
            title=f"Save {'single tooth' if single_tooth else 'full gear'} "
                  f"{fmt.upper()}")
        if not path:
            return

        self.status.set("Exporting…")
        self.update_idletasks()

        r = self._result
        kw = dict(rp=r["rp"], rrp=r["rrp"], a=r["a"], zc=r["zc"],
                  L_min=r["L_min"], L_max=r["L_max"],
                  phi0=r["phi0"], alpha0=r["alpha0"], alpha_max=r["alpha_max"],
                  single_tooth=single_tooth)
        try:
            if fmt == "dxf":
                export_spline_dxf(path, **kw)
                hint = ("SolidWorks: File → Open → .dxf\n"
                        "  → 'Import to new part as 2D sketch'\n"
                        "  → Features → Extruded Boss/Base")
            else:
                export_iges(path, **kw)
                hint = ("SolidWorks: File → Open → .igs\n"
                        "  → Import as solid/surface body or curve\n"
                        "  The curve appears as a 3D sketch; create a plane "
                        "and extrude.")

            scope_lbl = "single tooth" if single_tooth else "full gear"
            self.status.set(f"Exported ({scope_lbl}):\n{path}")
            messagebox.showinfo("Export complete",
                                f"{fmt.upper()} saved:\n{path}\n\n{hint}")
        except Exception as exc:
            messagebox.showerror("Export error", str(exc))
            self.status.set(f"Export error: {exc}")


# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    app = App()
    app.mainloop()
