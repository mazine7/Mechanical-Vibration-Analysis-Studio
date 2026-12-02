
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import solve_ivp
from io import BytesIO
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as PDFImage,
)


# ============================================================
# MECHANICAL VIBRATION SYSTEM
# ============================================================

class MechanicalVibrationSystem:
    """
    Single-degree-of-freedom mass-spring-damper system.

    Governing equation:
        m*x'' + c*x' + k*x = F0*sin(2*pi*f*t)
    """

    def __init__(self, mass, stiffness, damping):
        if mass <= 0:
            raise ValueError("Mass must be positive.")
        if stiffness <= 0:
            raise ValueError("Stiffness must be positive.")
        if damping < 0:
            raise ValueError("Damping cannot be negative.")

        self.mass = float(mass)
        self.stiffness = float(stiffness)
        self.damping = float(damping)

    @property
    def natural_frequency(self):
        """Undamped natural angular frequency (rad/s)."""
        return np.sqrt(self.stiffness / self.mass)

    @property
    def natural_frequency_hz(self):
        """Undamped natural frequency (Hz)."""
        return self.natural_frequency / (2 * np.pi)

    @property
    def critical_damping(self):
        """Critical damping coefficient (N.s/m)."""
        return 2 * np.sqrt(self.mass * self.stiffness)

    @property
    def damping_ratio(self):
        return self.damping / self.critical_damping

    @property
    def damped_frequency(self):
        """Damped angular frequency (rad/s), zero if not underdamped."""
        zeta = self.damping_ratio
        if zeta < 1:
            return self.natural_frequency * np.sqrt(1 - zeta**2)
        return 0.0

    @property
    def damped_frequency_hz(self):
        return self.damped_frequency / (2 * np.pi)

    @property
    def system_type(self):
        zeta = self.damping_ratio
        if np.isclose(zeta, 1.0, atol=1e-6):
            return "Critically Damped"
        if zeta < 1:
            return "Underdamped"
        return "Overdamped"

    def equations(self, time, state, force_amplitude, forcing_frequency_hz):
        displacement, velocity = state
        external_force = force_amplitude * np.sin(
            2 * np.pi * forcing_frequency_hz * time
        )
        acceleration = (
            external_force
            - self.damping * velocity
            - self.stiffness * displacement
        ) / self.mass
        return [velocity, acceleration]

    def simulate(
        self,
        initial_displacement=0.1,
        initial_velocity=0.0,
        duration=10.0,
        number_of_points=1000,
        force_amplitude=0.0,
        forcing_frequency=0.0,
    ):
        if duration <= 0:
            raise ValueError("Duration must be positive.")
        if number_of_points < 2:
            raise ValueError("Number of points must be at least 2.")

        time_points = np.linspace(0, duration, number_of_points)

        solution = solve_ivp(
            self.equations,
            [0, duration],
            [initial_displacement, initial_velocity],
            t_eval=time_points,
            args=(force_amplitude, forcing_frequency),
            rtol=1e-8,
            atol=1e-10,
        )

        if not solution.success:
            raise RuntimeError(f"Simulation failed: {solution.message}")

        time = solution.t
        displacement = solution.y[0]
        velocity = solution.y[1]

        external_force = force_amplitude * np.sin(
            2 * np.pi * forcing_frequency * time
        )

        acceleration = (
            external_force
            - self.damping * velocity
            - self.stiffness * displacement
        ) / self.mass

        return {
            "time": time,
            "displacement": displacement,
            "velocity": velocity,
            "acceleration": acceleration,
            "external_force": external_force,
        }


# ============================================================
# PDF REPORT GENERATOR
# ============================================================

def create_pdf_report(
    system,
    results,
    mass,
    stiffness,
    damping,
    simulation_mode,
    force_amplitude,
    forcing_frequency_hz,
):
    """Create a professional PDF report with engineering data and plots."""

    from reportlab.platypus import PageBreak, KeepTogether

    pdf_buffer = BytesIO()

    document = SimpleDocTemplate(
        pdf_buffer,
        pagesize=A4,
        rightMargin=1.7 * cm,
        leftMargin=1.7 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "VibrationReportTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=25,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=8,
    )

    section_style = ParagraphStyle(
        "VibrationSection",
        parent=styles["Heading2"],
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=8,
        spaceAfter=6,
    )

    story = []
    section_style = ParagraphStyle(
        "VibrationSection",
        parent=styles["Heading2"],
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=8,
        spaceAfter=6,
    )
    # ========================================================
    # PAGE 1: ENGINEERING RESULTS
    # ========================================================

    story.append(
        Paragraph(
            "Mechanical Vibration Analysis Report",
            title_style,
        )
    )

    story.append(
        Paragraph(
            f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["Normal"],
        )
    )

    story.append(Spacer(1, 10))

    # -------------------------
    # Analysis Setup
    # -------------------------

    story.append(
        Paragraph("1. Analysis Setup", section_style)
    )

    setup_data = [
        ["Parameter", "Value", "Unit"],
        ["Simulation Mode", simulation_mode, "-"],
        ["Mass", f"{mass:.3f}", "kg"],
        ["Stiffness", f"{stiffness:.3f}", "N/m"],
        ["Damping", f"{damping:.3f}", "N.s/m"],
        [
            "Initial Displacement",
            f"{results['displacement'][0]:.4f}",
            "m",
        ],
        ["Force Amplitude", f"{force_amplitude:.3f}", "N"],
        [
            "Excitation Frequency",
            f"{forcing_frequency_hz:.3f}",
            "Hz",
        ],
    ]

    setup_table = Table(
        setup_data,
        colWidths=[
            7.0 * cm,
            4.2 * cm,
            3.0 * cm,
        ],
    )

    setup_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#17365D"),
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white,
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                colors.grey,
            ),
            (
                "ROWBACKGROUNDS",
                (0, 1),
                (-1, -1),
                [
                    colors.white,
                    colors.HexColor("#F2F5F9"),
                ],
            ),
            (
                "ALIGN",
                (1, 1),
                (-1, -1),
                "CENTER",
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                5,
            ),
        ])
    )

    story.append(setup_table)

    # -------------------------
    # Engineering Results
    # -------------------------

    story.append(
        Paragraph("2. Engineering Results", section_style)
    )

    result_data = [
        ["Property", "Calculated Value"],
        [
            "Natural Frequency",
            f"{system.natural_frequency_hz:.3f} Hz",
        ],
        [
            "Damping Ratio",
            f"{system.damping_ratio:.4f}",
        ],
        [
            "Critical Damping",
            f"{system.critical_damping:.3f} N.s/m",
        ],
        [
            "Damped Frequency",
            f"{system.damped_frequency_hz:.3f} Hz",
        ],
        [
            "System Classification",
            system.system_type,
        ],
    ]

    result_table = Table(
        result_data,
        colWidths=[
            8.0 * cm,
            7.0 * cm,
        ],
    )

    result_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#17365D"),
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white,
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                colors.grey,
            ),
            (
                "ROWBACKGROUNDS",
                (0, 1),
                (-1, -1),
                [
                    colors.white,
                    colors.HexColor("#F2F5F9"),
                ],
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                5,
            ),
        ])
    )

    story.append(result_table)

    # -------------------------
    # Engineering Interpretation
    # -------------------------

    story.append(
        Paragraph(
            "3. Engineering Interpretation",
            section_style,
        )
    )

    zeta = system.damping_ratio

    if zeta < 1:
        interpretation = (
            "The system is underdamped and exhibits oscillatory "
            "motion. For free vibration, the oscillation amplitude "
            "decays with time."
        )

    elif np.isclose(zeta, 1.0, atol=1e-6):
        interpretation = (
            "The system is critically damped and returns to "
            "equilibrium without oscillation."
        )

    else:
        interpretation = (
            "The system is overdamped and returns to equilibrium "
            "without oscillation, generally more slowly than a "
            "critically damped system."
        )

    story.append(
        Paragraph(
            interpretation,
            styles["BodyText"],
        )
    )

    # ========================================================
    # PAGE 2: GRAPHS
    # ========================================================

    story.append(PageBreak())

    # -------------------------
    # Time-Domain Response
    # -------------------------

    story.append(
        Paragraph(
            "4. Time-Domain Response",
            section_style,
        )
    )

    # A 2x2 layout uses the page width more efficiently than four
    # narrow, vertically stacked charts.
    fig_time, axes = plt.subplots(
        2,
        2,
        figsize=(10.2, 6.0),
        sharex=True,
    )

    time_plot_specs = [
        (axes[0, 0], results["displacement"], "Displacement (m)"),
        (axes[0, 1], results["velocity"], "Velocity (m/s)"),
        (axes[1, 0], results["acceleration"], "Acceleration (m/s²)"),
        (axes[1, 1], results["external_force"], "External Force (N)"),
    ]

    for axis, series, label in time_plot_specs:
        axis.plot(
            results["time"],
            series,
            linewidth=1.9,
        )
        axis.set_title(label, fontsize=10, fontweight="bold", pad=7)
        axis.set_xlabel("Time (s)", fontsize=9)
        axis.tick_params(axis="both", labelsize=8)
        axis.grid(True, alpha=0.28, linestyle="--")
        axis.margins(x=0.02)

    fig_time.suptitle(
        "System Response Over Time",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig_time.tight_layout(pad=1.5)

    time_image_buffer = BytesIO()
    fig_time.savefig(
        time_image_buffer,
        format="png",
        dpi=240,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig_time)
    time_image_buffer.seek(0)

    story.append(
        PDFImage(
            time_image_buffer,
            width=16.8 * cm,
            height=10.2 * cm,
        )
    )
    story.append(Spacer(1, 5))

    # -------------------------
    # Frequency Response
    # -------------------------

    story.append(
        Paragraph(
            "5. Frequency Response",
            section_style,
        )
    )

    frequency_max = max(
        10.0,
        system.natural_frequency_hz * 3.0,
    )
    frequency = np.linspace(0.01, frequency_max, 600)
    omega = 2 * np.pi * frequency

    # With zero applied force, plot the frequency response per unit force.
    reference_force = force_amplitude if force_amplitude > 0 else 1.0
    response_amplitude = reference_force / np.sqrt(
        (stiffness - mass * omega**2) ** 2
        + (damping * omega) ** 2
    )

    if force_amplitude > 0:
        response_label = "Steady-state amplitude"
        y_label = "Displacement Amplitude (m)"
    else:
        response_label = "Response per unit force"
        y_label = "Displacement / Force (m/N)"

    fig_frequency, axis = plt.subplots(
        figsize=(10.2, 4.2),
    )
    axis.plot(
        frequency,
        response_amplitude,
        label=response_label,
        linewidth=2.2,
    )
    axis.axvline(
        system.natural_frequency_hz,
        linestyle="--",
        linewidth=1.5,
        label="Natural Frequency",
    )

    if forcing_frequency_hz > 0:
        axis.axvline(
            forcing_frequency_hz,
            linestyle=":",
            linewidth=1.6,
            label="Current Excitation",
        )

    axis.set_xlabel("Excitation Frequency (Hz)", fontsize=10)
    axis.set_ylabel(y_label, fontsize=10)
    axis.set_title("Frequency Response Curve", fontsize=11, fontweight="bold")
    axis.tick_params(axis="both", labelsize=9)
    axis.grid(True, alpha=0.28, linestyle="--")
    axis.legend(frameon=True, fontsize=8, loc="best")
    axis.margins(x=0.02)
    fig_frequency.tight_layout(pad=1.3)

    frequency_image_buffer = BytesIO()
    fig_frequency.savefig(
        frequency_image_buffer,
        format="png",
        dpi=240,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig_frequency)
    frequency_image_buffer.seek(0)

    story.append(
        PDFImage(
            frequency_image_buffer,
            width=16.8 * cm,
            height=8.5 * cm,
        )
    )

    # ========================================================
    # FOOTER
    # ========================================================

    def add_page_footer(canvas, doc):
        canvas.saveState()

        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)

        canvas.drawString(
            1.7 * cm,
            1.0 * cm,
            "Mechanical Vibration Analysis Studio",
        )

        canvas.drawRightString(
            A4[0] - 1.7 * cm,
            1.0 * cm,
            f"Page {doc.page}",
        )

        canvas.restoreState()

    document.build(
        story,
        onFirstPage=add_page_footer,
        onLaterPages=add_page_footer,
    )

    pdf_buffer.seek(0)

    return pdf_buffer
# ============================================================
# STREAMLIT APP
# ============================================================

st.set_page_config(
    page_title="Mechanical Vibration Analysis Studio",
    page_icon="⚙️",
    layout="wide",
)

st.title("⚙️ Mechanical Vibration Analysis Studio")
st.write("Interactive simulation of free and forced mechanical vibration systems.")

# Sidebar inputs
st.sidebar.header("System Parameters")

mass = st.sidebar.slider(
    "Mass (kg)", min_value=0.1, max_value=50.0,
    value=5.0, step=0.1
)
stiffness = st.sidebar.slider(
    "Stiffness (N/m)", min_value=10.0, max_value=10000.0,
    value=1000.0, step=10.0
)
damping = st.sidebar.slider(
    "Damping (N.s/m)", min_value=0.0, max_value=500.0,
    value=30.0, step=1.0
)
initial_displacement = st.sidebar.slider(
    "Initial Displacement (m)", min_value=-1.0, max_value=1.0,
    value=0.1, step=0.01
)
initial_velocity = st.sidebar.number_input(
    "Initial Velocity (m/s)", value=0.0, step=0.1
)
simulation_duration = st.sidebar.slider(
    "Simulation Duration (s)", min_value=1.0, max_value=30.0,
    value=10.0, step=1.0
)

st.sidebar.header("Excitation")
simulation_mode = st.sidebar.selectbox(
    "Simulation Mode", ["Free Vibration", "Forced Vibration"]
)

force_amplitude = 0.0
forcing_frequency_hz = 0.0

if simulation_mode == "Forced Vibration":
    force_amplitude = st.sidebar.slider(
        "Force Amplitude (N)", min_value=0.0, max_value=200.0,
        value=20.0, step=1.0
    )
    forcing_frequency_hz = st.sidebar.slider(
        "Excitation Frequency (Hz)", min_value=0.1, max_value=10.0,
        value=2.0, step=0.1
    )

# Create and run the system
system = MechanicalVibrationSystem(mass, stiffness, damping)

results = system.simulate(
    initial_displacement=initial_displacement,
    initial_velocity=initial_velocity,
    duration=simulation_duration,
    number_of_points=1200,
    force_amplitude=force_amplitude,
    forcing_frequency=forcing_frequency_hz,
)

# ============================================================
# ENGINEERING RESULTS
# ============================================================

st.header("Engineering Results")

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Natural Frequency", f"{system.natural_frequency_hz:.2f} Hz")
metric2.metric("Damping Ratio", f"{system.damping_ratio:.3f}")
metric3.metric("Critical Damping", f"{system.critical_damping:.2f} N.s/m")
metric4.metric("Damped Frequency", f"{system.damped_frequency_hz:.2f} Hz")

st.info(f"System Type: {system.system_type}")

# ============================================================
# FORCED VIBRATION METRICS
# ============================================================

if simulation_mode == "Forced Vibration":
    omega_excitation = 2 * np.pi * forcing_frequency_hz
    frequency_ratio = (
        forcing_frequency_hz / system.natural_frequency_hz
        if system.natural_frequency_hz > 0 else 0.0
    )

    steady_state_amplitude = force_amplitude / np.sqrt(
        (stiffness - mass * omega_excitation**2)**2
        + (damping * omega_excitation)**2
    )

    st.header("Forced Vibration Analysis")
    force_metric1, force_metric2, force_metric3 = st.columns(3)
    force_metric1.metric("Excitation Frequency", f"{forcing_frequency_hz:.2f} Hz")
    force_metric2.metric("Steady-State Amplitude", f"{steady_state_amplitude:.4f} m")
    force_metric3.metric("Frequency Ratio", f"{frequency_ratio:.2f}")

    if abs(frequency_ratio - 1.0) < 0.2:
        st.warning(
            "Excitation is near the natural frequency. "
            "The system may experience a strong response."
        )

# ============================================================
# TIME RESPONSE GRAPHS
# ============================================================

st.header("Time Response")

fig_time, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)

axes[0].plot(results["time"], results["displacement"])
axes[0].set_ylabel("Displacement (m)")
axes[0].grid(True)

axes[1].plot(results["time"], results["velocity"])
axes[1].set_ylabel("Velocity (m/s)")
axes[1].grid(True)

axes[2].plot(results["time"], results["acceleration"])
axes[2].set_ylabel("Acceleration (m/s²)")
axes[2].grid(True)

axes[3].plot(results["time"], results["external_force"])
axes[3].set_ylabel("Force (N)")
axes[3].set_xlabel("Time (s)")
axes[3].grid(True)

fig_time.tight_layout()
st.pyplot(fig_time)
plt.close(fig_time)

# ============================================================
# FREQUENCY RESPONSE
# ============================================================

st.header("Frequency Response")

frequency_max = max(10.0, system.natural_frequency_hz * 3.0)
frequency = np.linspace(0.01, frequency_max, 600)
omega = 2 * np.pi * frequency

reference_force = force_amplitude if force_amplitude > 0 else 1.0

frequency_amplitude = reference_force / np.sqrt(
    (stiffness - mass * omega**2)**2
    + (damping * omega)**2
)

fig_frequency, ax = plt.subplots(figsize=(10, 5))
ax.plot(frequency, frequency_amplitude, label="Displacement Amplitude")
ax.axvline(
    system.natural_frequency_hz,
    linestyle="--",
    label="Natural Frequency",
)
if forcing_frequency_hz > 0:
    ax.axvline(
        forcing_frequency_hz,
        linestyle=":",
        label="Current Excitation",
    )

ax.set_title("Frequency Response Curve")
ax.set_xlabel("Excitation Frequency (Hz)")
ax.set_ylabel("Displacement Amplitude (m)")
ax.grid(True)
ax.legend()
fig_frequency.tight_layout()

st.pyplot(fig_frequency)
plt.close(fig_frequency)

# ============================================================
# PDF REPORT DOWNLOAD
# ============================================================

st.header("Export Report")

pdf_buffer = create_pdf_report(
    system=system,
    results=results,
    mass=mass,
    stiffness=stiffness,
    damping=damping,
    simulation_mode=simulation_mode,
    force_amplitude=force_amplitude,
    forcing_frequency_hz=forcing_frequency_hz,
)

st.download_button(
    label="📄 Download Professional PDF Report",
    data=pdf_buffer,
    file_name="Mechanical_Vibration_Engineering_Report.pdf",
    mime="application/pdf",
)

# ============================================================
# FOOTER
# ============================================================

st.divider()
st.caption(
    "Mechanical Vibration Analysis Studio | "
    "Python • NumPy • SciPy • Matplotlib • Streamlit • ReportLab"
)
