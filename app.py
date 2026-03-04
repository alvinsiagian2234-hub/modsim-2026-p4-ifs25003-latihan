import numpy as np
from scipy.integrate import solve_ivp
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import math
from datetime import datetime

# ====================
# 1. KONFIGURASI & SETUP
# ====================

@dataclass
class TankConfig:
    """Konfigurasi parameter pam air (water tank)"""
    # Dimensi tank
    tank_radius: float = 1.0          # meter
    tank_height: float = 3.0           # meter
    
    # Parameter inlet (pengisian)
    inlet_diameter: float = 0.05       # meter (5 cm)
    inlet_velocity: float = 1.5         # m/s
    inlet_count: int = 1                # jumlah pipa inlet
    
    # Parameter outlet (pengosongan)
    outlet_diameter: float = 0.04       # meter (4 cm)
    outlet_coefficient: float = 0.62    # koefisien debit
    outlet_count: int = 1                # jumlah pipa outlet
    
    # Parameter proses
    initial_height: float = 0.0          # meter (tank kosong)
    gravity: float = 9.81                 # m/s²
    
    # Parameter simulasi
    simulation_time: float = 300.0        # detik
    time_step: float = 0.1                 # detik
    
    # Atribut yang dihitung (bukan parameter input)
    tank_area: float = field(init=False, default=None)
    inlet_area: float = field(init=False, default=None)
    outlet_area: float = field(init=False, default=None)
    tank_volume: float = field(init=False, default=None)
    
    def __post_init__(self):
        """Validasi konfigurasi dan hitung atribut turunan"""
        self.tank_area = math.pi * self.tank_radius ** 2
        self.inlet_area = math.pi * (self.inlet_diameter / 2) ** 2
        self.outlet_area = math.pi * (self.outlet_diameter / 2) ** 2
        self.tank_volume = self.tank_area * self.tank_height
    
    def copy(self):
        """Buat salinan konfigurasi"""
        params = {k: v for k, v in self.__dict__.items() 
                 if k not in ['tank_area', 'inlet_area', 'outlet_area', 'tank_volume']}
        new_config = TankConfig(**params)
        return new_config
    
    def update_parameter(self, parameter_name: str, value: float):
        """Update satu parameter dan hitung ulang atribut turunan"""
        if parameter_name in self.__annotations__:
            setattr(self, parameter_name, value)
            self.__post_init__()
        else:
            raise ValueError(f"Parameter {parameter_name} tidak valid")

# ====================
# 2. MODEL FISIKA
# ====================

class TankPhysicsModel:
    """Model fisika untuk sistem pam air"""
    
    def __init__(self, config: TankConfig):
        self.config = config
    
    def inlet_flow_rate(self) -> float:
        """Hitung debit inlet (m³/s)"""
        return self.config.inlet_area * self.config.inlet_velocity * self.config.inlet_count
    
    def outlet_flow_rate(self, water_height: float) -> float:
        """Hitung debit outlet berdasarkan ketinggian air (m³/s)"""
        if water_height <= 0:
            return 0.0
        
        # Rumus Torricelli: v = C * sqrt(2gh)
        outlet_velocity = self.config.outlet_coefficient * math.sqrt(2 * self.config.gravity * max(water_height, 0))
        return self.config.outlet_area * outlet_velocity * self.config.outlet_count
    
    def volume_to_height(self, volume: float) -> float:
        """Konversi volume ke ketinggian air"""
        return volume / self.config.tank_area if self.config.tank_area > 0 else 0
    
    def height_to_volume(self, height: float) -> float:
        """Konversi ketinggian ke volume air"""
        return height * self.config.tank_area
    
    def is_tank_full(self, water_height: float) -> bool:
        """Cek apakah tank penuh"""
        return water_height >= self.config.tank_height - 1e-6
    
    def is_tank_empty(self, water_height: float) -> bool:
        """Cek apakah tank kosong"""
        return water_height <= 1e-6

# ====================
# 3. SISTEM PERSAMAAN DIFERENSIAL
# ====================

class TankDifferentialEquations:
    """Sistem persamaan diferensial untuk simulasi pam air"""
    
    def __init__(self, physics_model: TankPhysicsModel):
        self.physics = physics_model
        self.config = physics_model.config
        self.mode = 'filling'  # Default mode
    
    def system_equations(self, t: float, y: np.ndarray) -> np.ndarray:
        """Sistem persamaan diferensial"""
        h = max(y[0], 0)  # ketinggian air tidak boleh negatif
        h = min(h, self.config.tank_height)  # tidak boleh melebihi tinggi tank
        
        # Hitung debit berdasarkan mode
        if self.mode == 'filling':
            Q_in = self.physics.inlet_flow_rate()
            Q_out = 0
        elif self.mode == 'emptying':
            Q_in = 0
            Q_out = self.physics.outlet_flow_rate(h)
        else:  # simultaneous
            Q_in = self.physics.inlet_flow_rate()
            Q_out = self.physics.outlet_flow_rate(h)
        
        # Hitung perubahan ketinggian
        if self.physics.is_tank_full(h) and Q_in > Q_out:
            dh_dt = 0
        elif self.physics.is_tank_empty(h) and Q_out > Q_in:
            dh_dt = 0
        else:
            dh_dt = (Q_in - Q_out) / self.config.tank_area
        
        return np.array([dh_dt])
    
    def get_initial_conditions(self, initial_height: float = None) -> np.ndarray:
        """Kondisi awal sistem"""
        if initial_height is not None:
            h0 = min(initial_height, self.config.tank_height)
        else:
            h0 = self.config.initial_height
        return np.array([h0])

# ====================
# 4. SIMULATOR UTAMA
# ====================

class WaterTankSimulator:
    """Simulator utama proses pam air"""
    
    def __init__(self, config: TankConfig):
        self.config = config
        self.physics = TankPhysicsModel(config)
        self.equations = TankDifferentialEquations(self.physics)
        
        # Results storage
        self.time_history = None
        self.height_history = None
        self.volume_history = None
        self.inlet_flow_history = None
        self.outlet_flow_history = None
        self.results = None
    
    def run_simulation(self, mode: str = 'filling', initial_height: float = None) -> Dict:
        """Jalankan simulasi"""
        
        # Set mode
        self.equations.mode = mode
        
        # Set initial height berdasarkan mode
        if mode == 'emptying' and initial_height is None:
            initial_height = self.config.tank_height  # Mulai dari penuh
        elif initial_height is None:
            initial_height = self.config.initial_height
        
        # Setup waktu
        t_span = (0, self.config.simulation_time)
        t_eval = np.arange(0, self.config.simulation_time, self.config.time_step)
        
        # Kondisi awal
        y0 = self.equations.get_initial_conditions(initial_height)
        
        # Selesaikan sistem ODE
        solution = solve_ivp(
            fun=self.equations.system_equations,
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-6,
            atol=1e-9
        )
        
        # Simpan hasil
        self.time_history = solution.t
        self.height_history = np.maximum(solution.y[0], 0)
        self.height_history = np.minimum(self.height_history, self.config.tank_height)
        
        self.volume_history = self.physics.height_to_volume(self.height_history)
        
        # Hitung riwayat debit
        if mode == 'filling':
            self.inlet_flow_history = np.full_like(self.time_history, self.physics.inlet_flow_rate())
            self.outlet_flow_history = np.zeros_like(self.time_history)
        elif mode == 'emptying':
            self.inlet_flow_history = np.zeros_like(self.time_history)
            self.outlet_flow_history = np.array([self.physics.outlet_flow_rate(h) for h in self.height_history])
        else:  # simultaneous
            self.inlet_flow_history = np.full_like(self.time_history, self.physics.inlet_flow_rate())
            self.outlet_flow_history = np.array([self.physics.outlet_flow_rate(h) for h in self.height_history])
        
        # Hitung metrik
        self.results = self._calculate_metrics(mode)
        
        return self.results
    
    def _calculate_metrics(self, mode: str) -> Dict:
        """Hitung metrik kualitas proses"""
        if self.time_history is None:
            raise ValueError("Jalankan simulasi terlebih dahulu")
        
        # Waktu mencapai penuh atau kosong
        full_time = self._get_time_to_full()
        empty_time = self._get_time_to_empty()
        
        # Hitung total volume
        total_volume_in = np.trapezoid(self.inlet_flow_history, self.time_history)
        total_volume_out = np.trapezoid(self.outlet_flow_history, self.time_history)
        
        # Hitung efisiensi
        if mode == 'filling':
            if self.config.tank_volume > 0:
                filling_efficiency = (self.volume_history[-1] / self.config.tank_volume * 100)
            else:
                filling_efficiency = 0
            emptying_efficiency = 0
        elif mode == 'emptying':
            filling_efficiency = 0
            initial_volume = self.height_history[0] * self.config.tank_area
            if initial_volume > 0:
                emptying_efficiency = ((initial_volume - self.volume_history[-1]) / initial_volume * 100)
            else:
                emptying_efficiency = 0
        else:  # simultaneous
            filling_efficiency = 50.0  # Default untuk mode simultaneous
            emptying_efficiency = 50.0
        
        metrics = {
            # Time metrics
            'time_to_full': full_time,
            'time_to_empty': empty_time,
            'simulation_time': self.time_history[-1],
            
            # Height metrics
            'max_height': np.max(self.height_history),
            'min_height': np.min(self.height_history),
            'final_height': self.height_history[-1],
            'avg_height': np.mean(self.height_history),
            
            # Volume metrics
            'max_volume': np.max(self.volume_history),
            'min_volume': np.min(self.volume_history),
            'final_volume': self.volume_history[-1],
            'tank_capacity': self.config.tank_volume,
            
            # Flow metrics
            'avg_inlet_flow': np.mean(self.inlet_flow_history),
            'avg_outlet_flow': np.mean(self.outlet_flow_history),
            'max_outlet_flow': np.max(self.outlet_flow_history),
            'total_volume_in': total_volume_in,
            'total_volume_out': total_volume_out,
            
            # Efficiency metrics
            'filling_efficiency': filling_efficiency,
            'emptying_efficiency': emptying_efficiency,
        }
        
        return metrics
    
    def _get_time_to_full(self) -> Optional[float]:
        """Waktu untuk mencapai penuh"""
        indices = np.where(self.height_history >= self.config.tank_height - 0.01)[0]
        if len(indices) > 0:
            return self.time_history[indices[0]]
        return None
    
    def _get_time_to_empty(self) -> Optional[float]:
        """Waktu untuk mencapai kosong"""
        indices = np.where(self.height_history <= 0.01)[0]
        if len(indices) > 0:
            return self.time_history[indices[0]]
        return None

# ====================
# 5. VISUALISASI dengan PLOTLY
# ====================

class PlotlyTankVisualization:
    """Kelas untuk visualisasi hasil simulasi pam air dengan Plotly"""
    
    @staticmethod
    def plot_water_profile(simulator: WaterTankSimulator, mode: str):
        """Plot profil ketinggian air"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Profil Ketinggian Air', 'Profil Volume Air',
                          'Debit Inlet vs Outlet', 'Hubungan Debit Outlet vs Ketinggian'),
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )
        
        time = simulator.time_history
        height = simulator.height_history
        volume = simulator.volume_history
        config = simulator.config
        
        # Plot 1: Ketinggian air
        fig.add_trace(
            go.Scatter(
                x=time, y=height,
                mode='lines',
                name='Ketinggian Air',
                line=dict(color='blue', width=2.5),
                hovertemplate='Waktu: %{x:.1f} detik<br>Ketinggian: %{y:.2f} m<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Garis referensi tinggi tank
        fig.add_hline(y=config.tank_height, line_dash="dash", line_color="red", 
                     opacity=0.7, annotation_text=f"Tinggi Tank ({config.tank_height:.1f} m)",
                     row=1, col=1)
        
        # Plot 2: Volume air
        fig.add_trace(
            go.Scatter(
                x=time, y=volume,
                mode='lines',
                name='Volume Air',
                line=dict(color='green', width=2.5),
                hovertemplate='Waktu: %{x:.1f} detik<br>Volume: %{y:.2f} m³<extra></extra>'
            ),
            row=1, col=2
        )
        
        # Garis referensi kapasitas tank
        fig.add_hline(y=config.tank_volume, line_dash="dash", line_color="red",
                     opacity=0.7, annotation_text=f"Kapasitas ({config.tank_volume:.1f} m³)",
                     row=1, col=2)
        
        # Plot 3: Debit inlet dan outlet
        fig.add_trace(
            go.Scatter(
                x=time, y=simulator.inlet_flow_history * 1000,
                mode='lines',
                name='Debit Inlet',
                line=dict(color='blue', width=2),
                hovertemplate='Waktu: %{x:.1f} detik<br>Debit Inlet: %{y:.2f} L/detik<extra></extra>'
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=time, y=simulator.outlet_flow_history * 1000,
                mode='lines',
                name='Debit Outlet',
                line=dict(color='red', width=2),
                hovertemplate='Waktu: %{x:.1f} detik<br>Debit Outlet: %{y:.2f} L/detik<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Plot 4: Hubungan debit vs ketinggian
        fig.add_trace(
            go.Scatter(
                x=height, y=simulator.outlet_flow_history * 1000,
                mode='lines',
                name='Debit Outlet',
                line=dict(color='purple', width=2),
                hovertemplate='Ketinggian: %{x:.2f} m<br>Debit: %{y:.2f} L/detik<extra></extra>'
            ),
            row=2, col=2
        )
        
        # Update layout
        mode_titles = {
            'filling': 'PENGISIAN TANK',
            'emptying': 'PENGOSONGAN TANK',
            'simultaneous': 'PENGISIAN & PENGOSONGAN BERSAMAAN'
        }
        
        fig.update_layout(
            title=dict(
                text=f'Simulasi Pam Air - {mode_titles.get(mode, mode.upper())}',
                font=dict(size=20)
            ),
            height=800,
            showlegend=True,
            hovermode="x unified",
            template="plotly_white"
        )
        
        # Update axis labels
        fig.update_xaxes(title_text="Waktu (detik)", row=1, col=1)
        fig.update_xaxes(title_text="Waktu (detik)", row=1, col=2)
        fig.update_xaxes(title_text="Waktu (detik)", row=2, col=1)
        fig.update_xaxes(title_text="Ketinggian Air (m)", row=2, col=2)
        
        fig.update_yaxes(title_text="Ketinggian (m)", row=1, col=1)
        fig.update_yaxes(title_text="Volume (m³)", row=1, col=2)
        fig.update_yaxes(title_text="Debit (L/detik)", row=2, col=1)
        fig.update_yaxes(title_text="Debit Outlet (L/detik)", row=2, col=2)
        
        return fig

# ====================
# 6. ANALISIS SENSITIVITAS
# ====================

class TankSensitivityAnalysis:
    """Analisis sensitivitas parameter"""
    
    @staticmethod
    def analyze_parameter_sensitivity(base_config: TankConfig,
                                     parameter_name: str,
                                     values: List[float],
                                     mode: str = 'filling') -> Dict:
        """Analisis sensitivitas untuk satu parameter"""
        results = []
        
        for value in values:
            # Create new config with modified parameter
            config = base_config.copy()
            config.update_parameter(parameter_name, value)
            
            # Run simulation
            simulator = WaterTankSimulator(config)
            metrics = simulator.run_simulation(mode)
            
            results.append({
                'value': value,
                'simulator': simulator,
                'metrics': metrics
            })
        
        return {
            'parameter': parameter_name,
            'results': results
        }

# ====================
# 7. APLIKASI STREAMLIT
# ====================

def create_sidebar():
    """Buat sidebar untuk input parameter"""
    st.sidebar.title("⚙️ Parameter Pam Air")
    
    st.sidebar.subheader("📏 Dimensi Tank")
    tank_radius = st.sidebar.slider("Radius Tank (m)", 0.5, 3.0, 1.0, 0.1)
    tank_height = st.sidebar.slider("Tinggi Tank (m)", 1.0, 5.0, 3.0, 0.1)
    
    st.sidebar.subheader("💧 Parameter Inlet")
    inlet_diameter = st.sidebar.slider("Diameter Pipa Inlet (cm)", 2.0, 15.0, 5.0, 0.5) / 100
    inlet_velocity = st.sidebar.slider("Kecepatan Inlet (m/s)", 0.5, 3.0, 1.5, 0.1)
    inlet_count = st.sidebar.number_input("Jumlah Pipa Inlet", 1, 5, 1)
    
    st.sidebar.subheader("💧 Parameter Outlet")
    outlet_diameter = st.sidebar.slider("Diameter Pipa Outlet (cm)", 2.0, 15.0, 4.0, 0.5) / 100
    outlet_coefficient = st.sidebar.slider("Koefisien Debit", 0.3, 0.9, 0.62, 0.01)
    outlet_count = st.sidebar.number_input("Jumlah Pipa Outlet", 1, 5, 1)
    
    st.sidebar.subheader("⏱️ Parameter Simulasi")
    simulation_time = st.sidebar.slider("Waktu Simulasi (detik)", 60, 600, 300, 30)
    
    # Advanced parameters
    with st.sidebar.expander("⚡ Parameter Lanjutan"):
        gravity = st.slider("Gravitasi (m/s²)", 9.5, 10.0, 9.81, 0.01)
        time_step = st.slider("Langkah Waktu (detik)", 0.01, 1.0, 0.1, 0.01)
        initial_height = st.slider("Ketinggian Awal (m)", 0.0, tank_height, 0.0, 0.1)
    
    # Buat konfigurasi
    config = TankConfig(
        tank_radius=tank_radius,
        tank_height=tank_height,
        inlet_diameter=inlet_diameter,
        inlet_velocity=inlet_velocity,
        inlet_count=inlet_count,
        outlet_diameter=outlet_diameter,
        outlet_coefficient=outlet_coefficient,
        outlet_count=outlet_count,
        gravity=gravity,
        simulation_time=float(simulation_time),
        time_step=time_step,
        initial_height=initial_height
    )
    
    return config, initial_height

def display_results(results: Dict, mode: str):
    """Tampilkan hasil simulasi"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if mode == 'filling':
            time_val = results['time_to_full']
            st.metric(
                "⏱️ Waktu hingga Penuh", 
                f"{time_val:.1f} detik" if time_val else "Tidak tercapai"
            )
        elif mode == 'emptying':
            time_val = results['time_to_empty']
            st.metric(
                "⏱️ Waktu hingga Kosong", 
                f"{time_val:.1f} detik" if time_val else "Tidak tercapai"
            )
        else:
            st.metric("⏱️ Mode", "Simultaneous")
        
        st.metric("📏 Ketinggian Akhir", f"{results['final_height']:.2f} m")
    
    with col2:
        st.metric("📊 Volume Akhir", f"{results['final_volume']:.2f} m³")
        st.metric("🎯 Kapasitas Tank", f"{results['tank_capacity']:.2f} m³")
    
    with col3:
        st.metric("💧 Debit Inlet", f"{results['avg_inlet_flow']*1000:.2f} L/detik")
        st.metric("💧 Debit Outlet Maks", f"{results['max_outlet_flow']*1000:.2f} L/detik")
    
    with col4:
        if mode == 'filling':
            st.metric("📈 Efisiensi Pengisian", f"{results['filling_efficiency']:.1f}%")
        elif mode == 'emptying':
            st.metric("📉 Efisiensi Pengosongan", f"{results['emptying_efficiency']:.1f}%")
        
        st.metric("📊 Total Volume In", f"{results['total_volume_in']:.2f} m³")

def main():
    """Aplikasi utama Streamlit"""
    st.set_page_config(
        page_title="Simulasi Pam Air",
        page_icon="💧",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Header
    st.title("💧 Simulasi Kontinu Pam Air (Water Tank)")
    st.markdown("""
    Aplikasi ini mensimulasikan proses pengisian dan pengosongan pam air secara kontinu 
    menggunakan model fisika dan persamaan diferensial.
    
    **👈 Gunakan sidebar untuk mengatur parameter simulasi**
    """)
    
    # Sidebar untuk input parameter
    config, initial_height = create_sidebar()
    
    # Mode simulasi
    st.subheader("🎮 Mode Simulasi")
    mode_options = {
        "Pengisian (Filling)": "filling",
        "Pengosongan (Emptying)": "emptying", 
        "Bersamaan (Simultaneous)": "simultaneous"
    }
    
    selected_mode = st.radio(
        "Pilih mode simulasi:",
        list(mode_options.keys()),
        horizontal=True
    )
    mode = mode_options[selected_mode]
    
    # Jalankan simulasi otomatis
    with st.spinner("⏳ Menjalankan simulasi..."):
        simulator = WaterTankSimulator(config)
        results = simulator.run_simulation(mode, initial_height)
    
    st.success("✅ Simulasi selesai!")
    
    # Tampilkan hasil metrics
    st.subheader("📊 Hasil Simulasi")
    display_results(results, mode)
    
    # Tab untuk visualisasi
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Grafik Profil Air", 
        "📋 Data Simulasi", 
        "🔍 Analisis Sensitivitas",
        "📝 Informasi"
    ])
    
    with tab1:
        st.subheader(f"Profil Air - Mode {selected_mode}")
        fig = PlotlyTankVisualization.plot_water_profile(simulator, mode)
        st.plotly_chart(fig, use_container_width=True)
        
        # Interpretasi grafik
        with st.expander("📖 Interpretasi Grafik"):
            st.markdown("""
            **Interpretasi Grafik:**
            1. **Profil Ketinggian Air**: Menunjukkan perubahan ketinggian air terhadap waktu
            2. **Profil Volume Air**: Menunjukkan perubahan volume air terhadap waktu
            3. **Debit Inlet vs Outlet**: Perbandingan debit masuk dan keluar
            4. **Hubungan Debit vs Ketinggian**: Menunjukkan hubungan kuadratik (Torricelli)
            """)
    
    with tab2:
        st.subheader("Data Simulasi")
        
        # Buat dataframe dari hasil
        data = {
            'Waktu (detik)': simulator.time_history,
            'Ketinggian (m)': simulator.height_history,
            'Volume (m³)': simulator.volume_history,
            'Debit Inlet (L/detik)': simulator.inlet_flow_history * 1000,
            'Debit Outlet (L/detik)': simulator.outlet_flow_history * 1000
        }
        
        df = pd.DataFrame(data)
        
        # Tampilkan tabel
        st.dataframe(
            df.head(100).style.format({
                'Waktu (detik)': '{:.1f}',
                'Ketinggian (m)': '{:.3f}',
                'Volume (m³)': '{:.3f}',
                'Debit Inlet (L/detik)': '{:.2f}',
                'Debit Outlet (L/detik)': '{:.2f}'
            }),
            use_container_width=True,
            height=400
        )
        
        # Download button
        csv = df.to_csv(index=False)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.download_button(
            label="📥 Download Data sebagai CSV",
            data=csv,
            file_name=f"simulasi_pam_air_{mode}_{timestamp}.csv",
            mime="text/csv"
        )
    
    with tab3:
        st.subheader("Analisis Sensitivitas Parameter")
        
        # Pilih parameter untuk analisis
        param_options = {
            "Radius Tank": "tank_radius",
            "Tinggi Tank": "tank_height",
            "Diameter Inlet": "inlet_diameter",
            "Kecepatan Inlet": "inlet_velocity"
        }
        
        selected_param = st.selectbox(
            "Pilih parameter untuk analisis:",
            list(param_options.keys())
        )
        
        if st.button("Jalankan Analisis", type="primary"):
            param_name = param_options[selected_param]
            
            # Tentukan range nilai
            if param_name == "tank_radius":
                values = [0.8, 1.0, 1.2, 1.5, 2.0]
            elif param_name == "tank_height":
                values = [2.0, 2.5, 3.0, 3.5, 4.0]
            elif param_name == "inlet_diameter":
                values = [0.03, 0.04, 0.05, 0.06, 0.07]
            else:  # inlet_velocity
                values = [1.0, 1.25, 1.5, 1.75, 2.0]
            
            with st.spinner(f"Menjalankan analisis untuk {selected_param}..."):
                analysis = TankSensitivityAnalysis.analyze_parameter_sensitivity(
                    config, param_name, values, mode
                )
                
                # Buat dataframe hasil
                analysis_data = []
                for result in analysis['results']:
                    time_metric = result['metrics']['time_to_full'] if mode == 'filling' else result['metrics']['time_to_empty']
                    efficiency = result['metrics']['filling_efficiency'] if mode == 'filling' else result['metrics']['emptying_efficiency']
                    
                    analysis_data.append({
                        'Nilai Parameter': result['value'],
                        'Waktu Proses (detik)': time_metric or 0,
                        'Volume Akhir (m³)': result['metrics']['final_volume'],
                        'Efisiensi (%)': efficiency
                    })
                
                df_analysis = pd.DataFrame(analysis_data)
                
                # Tampilkan tabel
                st.dataframe(df_analysis.style.format({
                    'Nilai Parameter': '{:.2f}',
                    'Waktu Proses (detik)': '{:.1f}',
                    'Volume Akhir (m³)': '{:.2f}',
                    'Efisiensi (%)': '{:.1f}'
                }), use_container_width=True)
                
                # Buat grafik
                fig = go.Figure()
                
                fig.add_trace(go.Scatter(
                    x=df_analysis['Nilai Parameter'],
                    y=df_analysis['Efisiensi (%)'],
                    mode='lines+markers',
                    name='Efisiensi',
                    line=dict(color='blue', width=2),
                    hovertemplate='%{x:.2f}: %{y:.1f}%<extra></extra>'
                ))
                
                fig.update_layout(
                    title=f"Sensitivitas {selected_param}",
                    xaxis_title=selected_param,
                    yaxis_title="Efisiensi (%)",
                    template="plotly_white",
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.subheader("📝 Informasi Model")
        
        with st.expander("Model Fisika"):
            st.markdown("""
            ### Model Fisika Water Tank
            
            **Persamaan Diferensial:**
            $$\\frac{dh}{dt} = \\frac{Q_{in} - Q_{out}}{A_{tank}}$$
            
            **Debit Outlet (Torricelli):**
            $$Q_{out} = C_d \\cdot A_{outlet} \\cdot \\sqrt{2gh}$$
            
            Dimana:
            - h = Ketinggian air (m)
            - Q_in = Debit inlet (m³/s)
            - Q_out = Debit outlet (m³/s)
            - A_tank = Luas penampang tank (m²)
            - C_d = Koefisien debit
            - g = Gravitasi (9.81 m/s²)
            """)
        
        with st.expander("Parameter Simulasi"):
            param_dict = {
                "Radius Tank": f"{config.tank_radius} m",
                "Tinggi Tank": f"{config.tank_height} m",
                "Volume Tank": f"{config.tank_volume:.2f} m³",
                "Diameter Inlet": f"{config.inlet_diameter*100:.1f} cm",
                "Kecepatan Inlet": f"{config.inlet_velocity} m/s",
                "Diameter Outlet": f"{config.outlet_diameter*100:.1f} cm",
                "Koefisien Debit": f"{config.outlet_coefficient}",
                "Waktu Simulasi": f"{config.simulation_time} detik"
            }
            
            for param, value in param_dict.items():
                st.write(f"**{param}:** {value}")
    
    # Footer
    st.markdown("---")
    st.markdown("💧 **Water Tank Simulation** - Dibuat dengan Streamlit & Plotly")

if __name__ == "__main__":
    main()