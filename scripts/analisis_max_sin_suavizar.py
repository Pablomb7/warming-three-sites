# -*- coding: utf-8 -*-
"""
Created on Wed Feb 18 13:11:53 2026

@author: Pablo
"""

"""
ANÁLISIS DE TEMPERATURAS MÁXIMAS (SIN SUAVIZAR)
Períodos de 30 años: 1971-2000, 1981-2010, 1991-2020
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configuración de estilo para las gráficas
plt.style.use('ggplot')
sns.set_palette("husl")

def cargar_datos(ruta_carpeta):
    """
    Carga todos los archivos JSON de la carpeta y los combina en un DataFrame
    """
    print("=" * 60)
    print("CARGANDO DATOS METEOROLÓGICOS")
    print("=" * 60)
    
    # Buscar todos los archivos .txt en la carpeta
    patron = os.path.join(ruta_carpeta, "*.txt")
    archivos = glob.glob(patron)
    
    if not archivos:
        print(f"❌ No se encontraron archivos .txt en: {ruta_carpeta}")
        return None
    
    print(f"✅ Encontrados {len(archivos)} archivos")
    
    # Lista para almacenar los DataFrames individuales
    dataframes = []
    
    for archivo in archivos:
        try:
            df_temp = pd.read_json(archivo)
            dataframes.append(df_temp)
            print(f"  ✓ Cargado: {os.path.basename(archivo)} ({len(df_temp)} registros)")
        except Exception as e:
            print(f"  ⚠ Error en {os.path.basename(archivo)}: {e}")
    
    # Combinar todos los DataFrames
    if dataframes:
        df_completo = pd.concat(dataframes, ignore_index=True)
        print(f"\n✅ Total registros combinados: {len(df_completo)}")
        return df_completo
    else:
        print("❌ No se pudo cargar ningún archivo")
        return None

def limpiar_datos(df):
    print("\n" + "=" * 60)
    print("LIMPIANDO Y TRANSFORMANDO DATOS")
    print("=" * 60)
    
    df_limpio = df.copy()
    df_limpio['fecha'] = pd.to_datetime(df_limpio['fecha'])
    df_limpio['año'] = df_limpio['fecha'].dt.year
    df_limpio['mes'] = df_limpio['fecha'].dt.month
    df_limpio['dia'] = df_limpio['fecha'].dt.day
    df_limpio['dia_del_año'] = df_limpio['fecha'].dt.dayofyear
    
    # Limpiar tmax y tmin
    for col in ['tmax', 'tmin']:
        if col in df_limpio.columns:
            df_limpio[col] = pd.to_numeric(
                df_limpio[col].astype(str).str.replace(',', '.'), 
                errors='coerce'
            )
    
    print(f"✅ Rango de fechas: {df_limpio['fecha'].min().date()} a {df_limpio['fecha'].max().date()}")
    print(f"✅ Registros totales: {len(df_limpio)}")
    print(f"✅ Años cubiertos: {df_limpio['año'].min()} - {df_limpio['año'].max()}")
    
    return df_limpio

def crear_grafica_tmax_periodo_cruda(df, año_inicio, año_fin, ruta_guardado, limites_ejes=None):
    """
    Crea una gráfica para un período específico SIN SUAVIZAR mostrando:
    - Media de las temperaturas máximas diarias (cruda)
    - Máxima de las máximas diarias (cruda)
    - Mínima de las máximas diarias (cruda)
    """
    periodo_str = f"{año_inicio}-{año_fin}"
    
    # Filtrar datos del período
    mask = (df['año'] >= año_inicio) & (df['año'] <= año_fin)
    datos_periodo = df[mask].copy()
    
    print(f"\n  📊 Generando gráfica para {periodo_str}: {len(datos_periodo)} registros")
    
    if len(datos_periodo) == 0:
        print(f"     ⚠ Sin datos para este período")
        return None
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Agrupar por día del año para calcular estadísticas de las máximas
    stats_diarias = datos_periodo.groupby('dia_del_año')['tmax'].agg([
        'mean', 'max', 'min', 'std', 'count'
    ]).reset_index()
    
    # SIN VENTANA MÓVIL - valores crudos
    
    # Área sombreada para el rango (max-min)
    ax.fill_between(
        stats_diarias['dia_del_año'],
        stats_diarias['min'],
        stats_diarias['max'],
        alpha=0.15,
        color='#F18F01',
        label='Rango (máx - mín de las máximas)'
    )
    
    # Línea de media cruda
    ax.plot(
        stats_diarias['dia_del_año'],
        stats_diarias['mean'],
        color='#2E86AB',
        linewidth=1.5,
        marker='o',
        markersize=2,
        linestyle='-',
        alpha=0.7,
        label='Media de las máximas diarias'
    )
    
    # Línea de máxima cruda
    ax.plot(
        stats_diarias['dia_del_año'],
        stats_diarias['max'],
        color='#E71D36',
        linewidth=1,
        marker='^',
        markersize=2,
        linestyle='-',
        alpha=0.5,
        label='Máxima del período'
    )
    
    # Línea de mínima cruda
    ax.plot(
        stats_diarias['dia_del_año'],
        stats_diarias['min'],
        color='#2E933C',
        linewidth=1,
        marker='v',
        markersize=2,
        linestyle='-',
        alpha=0.5,
        label='Mínima del período'
    )
    
    # Configurar el gráfico
    años_en_periodo = sorted(datos_periodo['año'].unique())
    ax.set_title(f'Temperaturas Máximas (SIN SUAVIZAR) - Período {periodo_str}\n'
                 f'({len(datos_periodo)} registros, {len(años_en_periodo)} años: {min(años_en_periodo)}-{max(años_en_periodo)})', 
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Día del Año', fontsize=12, fontweight='bold')
    ax.set_ylabel('Temperatura Máxima (°C)', fontsize=12, fontweight='bold')
    
    # Configurar eje X con nombres de meses
    meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
             'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
    dias_mes = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    ax.set_xticks(dias_mes)
    ax.set_xticklabels(meses)
    
    # Aplicar límites de ejes si se proporcionan
    if limites_ejes:
        ax.set_xlim(limites_ejes[0])
        ax.set_ylim(limites_ejes[1])
    
    # Añadir cuadrícula
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Añadir leyenda
    ax.legend(loc='upper right', fontsize=9)
    
    # Ajustar layout
    plt.tight_layout()
    
    # Guardar la gráfica
    nombre_archivo = f"tmax_{periodo_str.replace('-', '_')}_cruda.png"
    ruta_completa = os.path.join(ruta_guardado, nombre_archivo)
    fig.savefig(ruta_completa, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"     ✓ Guardada: {nombre_archivo}")
    print(f"     ✓ Años incluidos: {min(años_en_periodo)}-{max(años_en_periodo)} ({len(años_en_periodo)} años)")
    
    return ruta_completa

def crear_grafica_superpuesta_tmax_cruda(df, periodos, ruta_guardado):
    """
    Crea una gráfica con las medias de los tres períodos superpuestas SIN SUAVIZAR
    """
    print(f"\n  📊 Creando gráfica superpuesta (sin suavizar)...")
    
    fig, ax = plt.subplots(figsize=(15, 8))
    
    # Colores para cada período
    colores = [
        '#FF6B6B',  # Rojo para 1971-2000
        '#008000',  # Green para 1981-2010
        '#45B7D1'   # Azul para 1991-2020
    ]
    
    # Calcular límites globales
    temp_max_global = df['tmax'].max()
    temp_min_global = df['tmax'].min()
    margen = (temp_max_global - temp_min_global) * 0.1
    
    # Graficar cada período
    for (año_inicio, año_fin, periodo_str), color in zip(periodos, colores):
        mask = (df['año'] >= año_inicio) & (df['año'] <= año_fin)
        datos_periodo = df[mask]
        
        if len(datos_periodo) > 0:
            stats = datos_periodo.groupby('dia_del_año')['tmax'].mean().reset_index()
            
            ax.plot(
                stats['dia_del_año'],
                stats['tmax'],
                color=color,
                linewidth=1.5,
                alpha=0.7,
                label=f'{periodo_str}'
            )
    
    # Configurar el gráfico
    ax.set_title('ESTACIÓN ALBACETE: COMPARACIÓN DE TEMPERATURAS MÁXIMAS (SIN SUAVIZAR)\nPeríodos de 30 años superpuestos', 
                 fontsize=16, fontweight='bold', pad=20)
    
    texto_estadisticas = "Temperatura máxima media periodo:\n"
    for (año_inicio, año_fin, periodo_str), color in zip(periodos, colores):
        mask = (df['año'] >= año_inicio) & (df['año'] <= año_fin)
        media_periodo = df[mask]['tmax'].mean()  # Cambia 'tmed' por 'tmax' o 'tmin' según el script
        texto_estadisticas += f"{periodo_str}: {media_periodo:.2f}°C  "

    ax.text(0.02, 0.02, texto_estadisticas, transform=ax.transAxes, fontsize=10,
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.set_xlabel('Día del Año', fontsize=12, fontweight='bold')
    ax.set_ylabel('Temperatura Máxima Media (°C)', fontsize=12, fontweight='bold')
    
    # Configurar eje X con meses
    meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
             'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
    dias_mes = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    ax.set_xticks(dias_mes)
    ax.set_xticklabels(meses)
    
    ax.set_ylim(temp_min_global - margen, temp_max_global + margen)
    ax.set_xlim(0, 366)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.legend(loc='upper right', fontsize=10)
    
    plt.tight_layout()
    
    nombre_archivo = "tmax_comparativa_superpuesta_30a_cruda.png"
    ruta_completa = os.path.join(ruta_guardado, nombre_archivo)
    fig.savefig(ruta_completa, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"     ✓ Guardada: {nombre_archivo}")
    
    return ruta_completa

def crear_subplots_tmax_cruda(df, periodos, ruta_guardado):
    """
    Crea una gráfica con tres subplots (uno por período) SIN SUAVIZAR
    """
    print(f"\n  📊 Creando subplots comparativos (sin suavizar)...")
    
    colores = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    # Calcular límites globales
    temp_max_global = df['tmax'].max()
    temp_min_global = df['tmax'].min()
    margen = (temp_max_global - temp_min_global) * 0.1
    
    fig, axes = plt.subplots(3, 1, figsize=(15, 18), sharex=True, sharey=True)
    
    for idx, ((año_inicio, año_fin, periodo_str), ax, color) in enumerate(zip(periodos, axes, colores)):
        mask = (df['año'] >= año_inicio) & (df['año'] <= año_fin)
        datos_periodo = df[mask]
        
        if len(datos_periodo) > 0:
            stats = datos_periodo.groupby('dia_del_año')['tmax'].agg(['mean', 'max', 'min']).reset_index()
            
            # Rango
            ax.fill_between(
                stats['dia_del_año'],
                stats['min'],
                stats['max'],
                alpha=0.15,
                color=color
            )
            
            # Media
            ax.plot(
                stats['dia_del_año'],
                stats['mean'],
                color=color,
                linewidth=1.5,
                marker='.',
                markersize=1,
                alpha=0.8,
                label='Media'
            )
            
            # Máximas y mínimas
            ax.plot(stats['dia_del_año'], stats['max'], 
                   color=color, linestyle='-', linewidth=0.8, alpha=0.4, label='Máx')
            ax.plot(stats['dia_del_año'], stats['min'], 
                   color=color, linestyle='-', linewidth=0.8, alpha=0.4, label='Mín')
            
            años_en_periodo = sorted(datos_periodo['año'].unique())
            ax.set_title(f'Período {periodo_str} - {len(años_en_periodo)} años ({min(años_en_periodo)}-{max(años_en_periodo)})', 
                        fontsize=14, fontweight='bold')
            ax.set_ylabel('Tª Máx (°C)', fontsize=11)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.legend(loc='upper right', ncol=3, fontsize=9)
            ax.set_ylim(temp_min_global - margen, temp_max_global + margen)
            
            if idx == 2:
                meses = ['Ene', 'Feb', 'Mar', 'Abr', 'May', 'Jun', 
                         'Jul', 'Ago', 'Sep', 'Oct', 'Nov', 'Dic']
                dias_mes = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
                ax.set_xticks(dias_mes)
                ax.set_xticklabels(meses)
                ax.set_xlabel('Día del Año', fontsize=12, fontweight='bold')
    
    plt.suptitle('TEMPERATURAS MÁXIMAS (SIN SUAVIZAR) - COMPARACIÓN POR PERÍODOS DE 30 AÑOS', 
                 fontsize=18, fontweight='bold', y=0.95)
    plt.tight_layout()
    
    nombre_archivo = "tmax_subplots_30a_cruda.png"
    ruta_completa = os.path.join(ruta_guardado, nombre_archivo)
    fig.savefig(ruta_completa, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"     ✓ Guardada: {nombre_archivo}")
    
    return ruta_completa


def generar_histogramas_mensuales(df, variable, periodos, colores_periodos, ruta_guardado, bins_global=None):
    """
    Genera 12 gráficas (una por mes) con histogramas superpuestos de la variable
    para los tres períodos, usando solo el contorno (barras huecas).
    """
    print(f"\n📊 Generando histogramas mensuales para {variable} - Períodos de 30 años")
    
    if bins_global is None:
        v_min = np.floor(df[variable].min())
        v_max = np.ceil(df[variable].max())
        bins_global = np.arange(v_min, v_max + 1, 1)
        print(f"   Bins globales: {len(bins_global)-1} intervalos de {bins_global[0]} a {bins_global[-1]}")

    carpeta_salida = os.path.join(ruta_guardado, f'histogramas_{variable}')
    os.makedirs(carpeta_salida, exist_ok=True)

    for mes in range(1, 13):
        fig, ax = plt.subplots(figsize=(12, 7))
        
        df_mes = df[df['mes'] == mes].copy()
        meses_nombre = ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio',
                        'Julio', 'Agosto', 'Septiembre', 'Octubre', 'Noviembre', 'Diciembre']
        
        # Guardar los centros de los bins para las líneas
        centros_bins = (bins_global[:-1] + bins_global[1:]) / 2
        ancho_bin = bins_global[1] - bins_global[0]
        
        for (inicio, fin, etiqueta), color in zip(periodos, colores_periodos):
            mask = (df_mes['año'] >= inicio) & (df_mes['año'] <= fin)
            datos_periodo = df_mes.loc[mask, variable].dropna().values

            if len(datos_periodo) == 0:
                continue

            # Calcular histograma
            hist, _ = np.histogram(datos_periodo, bins=bins_global)
            hist_norm = hist / len(datos_periodo) * 100

            # DIBUJAR COMO LÍNEA (barras huecas)
            # Opción 1: Línea con marcadores en los centros
            """
            ax.plot(centros_bins, hist_norm, 
                   color=color, 
                   linewidth=2,
                   marker='o',
                   markersize=4,
                   label=f'{etiqueta}',
                   alpha=0.8)
            """
            # Opción 2 (alternativa): Escalera - más fiel al histograma
            # Descomenta esto y comenta la de arriba si prefieres escalera
            ax.step(bins_global[:-1], hist_norm, where='post',
                   color=color, linewidth=2, label=f'{etiqueta}')

        # Calcular media del período completo para referencia
        media_mes = df_mes[variable].mean()
        
        ax.set_title(f'Distribución de temperaturas {variable.upper()} - {meses_nombre[mes-1]}\n'
                     f'Alicante - Períodos 30 años | Media {media_mes:.1f}°C', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel(f'Temperatura {variable.upper()} [°C]', fontsize=12)
        ax.set_ylabel('Frecuencia relativa [%]', fontsize=12)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(bins_global[0], bins_global[-1])
        
        # Línea vertical de la media
        ax.axvline(x=media_mes, color='gray', linestyle='--', linewidth=1, alpha=0.5)

        nombre_archivo = f"hist_{variable}_{mes:02d}_{meses_nombre[mes-1].lower()}.png"
        ruta_completa = os.path.join(carpeta_salida, nombre_archivo)
        plt.tight_layout()
        plt.savefig(ruta_completa, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  ✓ Generado: {nombre_archivo}")

    print(f"✅ Histogramas de {variable} guardados en {carpeta_salida}")
    return ruta_completa
    


# =====================================================================
# NUEVO: Histogramas para períodos de 5 años del siglo XXI
# =====================================================================
periodos_5a = [
    (2001, 2005, '2001-2005'),
    (2006, 2010, '2006-2010'),
    (2011, 2015, '2011-2015'),
    (2016, 2020, '2016-2020'),
    (2021, 2025, '2021-2025')
]

colores_periodos_5a = [
    '#4575B4',  # Azul oscuro (2001-2005)
    '#74ADD1',  # Azul medio (2006-2010)
    '#ABD9E9',  # Azul claro (2011-2015)
    '#FDAE61',  # Naranja claro (2016-2020)
    '#D73027'   # Rojo (2021-2025)
]

def generar_histogramas_mensuales_5a(df, variable, periodos_5a, colores_periodos_5a, ruta_guardado, bins_global=None):
    """
    Genera 12 gráficas (una por mes) con histogramas superpuestos de la variable
    para los períodos de 5 años, usando solo el contorno (barras huecas).
    """
    print(f"\n📊 Generando histogramas mensuales para {variable} - Períodos de 5 años")
    
    df_xxi = df[df['año'] >= 2001].copy()
    
    if len(df_xxi) == 0:
        print(f"  ⚠ No hay datos del siglo XXI para {variable}")
        return
    
    if bins_global is None:
        v_min = np.floor(df_xxi[variable].min())
        v_max = np.ceil(df_xxi[variable].max())
        bins_global = np.arange(v_min, v_max + 1, 1)
        print(f"   Bins globales: {len(bins_global)-1} intervalos de {bins_global[0]} a {bins_global[-1]}")

    carpeta_salida = os.path.join(ruta_guardado, f'histogramas_{variable}_5a')
    os.makedirs(carpeta_salida, exist_ok=True)

    for mes in range(1, 13):
        fig, ax = plt.subplots(figsize=(12, 7))
        
        df_mes = df_xxi[df_xxi['mes'] == mes].copy()
        meses_nombre = ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio',
                        'Julio', 'Agosto', 'Septiembre', 'Octubre', 'Noviembre', 'Diciembre']
        
        centros_bins = (bins_global[:-1] + bins_global[1:]) / 2
        ancho_bin = bins_global[1] - bins_global[0]
        hay_datos = False

        for (inicio, fin, etiqueta), color in zip(periodos_5a, colores_periodos_5a):
            mask = (df_mes['año'] >= inicio) & (df_mes['año'] <= fin)
            datos_periodo = df_mes.loc[mask, variable].dropna().values

            if len(datos_periodo) == 0:
                continue
            
            hay_datos = True
            hist, _ = np.histogram(datos_periodo, bins=bins_global)
            hist_norm = hist / len(datos_periodo) * 100

            # DIBUJAR COMO LÍNEA (barras huecas)
            ax.step(bins_global[:-1], hist_norm, where='post',
                   color=color, linewidth=2, label=f'{etiqueta}')

        if not hay_datos:
            plt.close(fig)
            continue

        media_xxi = df_mes[variable].mean()
        
        ax.set_title(f'Distribución de temperaturas {variable.upper()} - {meses_nombre[mes-1]}\n'
                     f'Alicante - Períodos de 5 años (Siglo XXI) | Media {media_xxi:.1f}°C', 
                     fontsize=14, fontweight='bold')
        ax.set_xlabel(f'Temperatura {variable.upper()} [°C]', fontsize=12)
        ax.set_ylabel('Frecuencia relativa [%]', fontsize=12)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(bins_global[0], bins_global[-1])
        ax.axvline(x=media_xxi, color='gray', linestyle='--', linewidth=1, alpha=0.5)

        nombre_archivo = f"hist_{variable}_{mes:02d}_{meses_nombre[mes-1].lower()}_5a.png"
        ruta_completa = os.path.join(carpeta_salida, nombre_archivo)
        plt.tight_layout()
        plt.savefig(ruta_completa, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  ✓ Generado: {nombre_archivo}")

    print(f"✅ Histogramas de {variable} (5 años) guardados en {carpeta_salida}")
    return ruta_completa

def main():
    """
    Función principal del programa
    """
    print("\n" + "=" * 60)
    print("ANÁLISIS DE TEMPERATURAS MÁXIMAS (SIN SUAVIZAR) - PERÍODOS DE 30 AÑOS")
    print("=" * 60)
    print("Períodos:1971-1980, 1981-2010, 1991-2020")
    print("=" * 60)
    
    # Ruta a la carpeta de datos (MODIFICA ESTO SEGÚN TUS DATOS)
    # ----------------------------------------------------------
    import os
    ruta_carpeta = os.environ.get("STATION_DATA_DIR", os.path.join("data", "Datos_Alicante"))
    # ----------------------------------------------------------
    
    print(f"📁 Carpeta de datos: {ruta_carpeta}")
    
    # Verificar que la carpeta existe
    if not os.path.exists(ruta_carpeta):
        print(f"❌ La carpeta {ruta_carpeta} no existe")
        print("Por favor, verifica la ruta o modifícala en el código")
        return
    
    # 1. Cargar datos
    df_raw = cargar_datos(ruta_carpeta)
    if df_raw is None:
        return
    
    # 2. Limpiar datos
    df_limpio = limpiar_datos(df_raw)
    
    # 3. Definir períodos (cada uno con sus 30 años)
    periodos = [
        (1971, 2000, '1971-2000'),
        (1981, 2010, '1981-2010'),
        (1991, 2020, '1991-2020')
    ]
    
    # 4. Verificar disponibilidad de datos para cada período
    print("\n" + "=" * 60)
    print("VERIFICANDO DATOS POR PERÍODO:")
    print("=" * 60)
    
    for año_inicio, año_fin, periodo_str in periodos:
        mask = (df_limpio['año'] >= año_inicio) & (df_limpio['año'] <= año_fin)
        datos_periodo = df_limpio[mask]
        años_disponibles = sorted(datos_periodo['año'].unique())
        
        print(f"\n📊 {periodo_str}:")
        print(f"   • Registros: {len(datos_periodo)}")
        print(f"   • Años disponibles: {len(años_disponibles)}/{año_fin - año_inicio + 1}")
        if años_disponibles:
            print(f"   • Rango: {min(años_disponibles)}-{max(años_disponibles)}")
            
            # Mostrar años faltantes si los hay
            años_esperados = set(range(año_inicio, año_fin + 1))
            años_faltantes = sorted(años_esperados - set(años_disponibles))
            if años_faltantes:
                print(f"   • ⚠ Años faltantes: {años_faltantes}")
    
    # 5. Calcular límites globales
    temp_max_global = df_limpio['tmax'].max()
    temp_min_global = df_limpio['tmax'].min()
    margen = (temp_max_global - temp_min_global) * 0.1
    limites_globales = [(0, 366), (temp_min_global - margen, temp_max_global + margen)]
    
    print(f"\n📊 Escala común para todas las gráficas:")
    print(f"   Eje Y: {temp_min_global - margen:.1f}°C a {temp_max_global + margen:.1f}°C")
    
    # 6. Generar gráficas
    print("\n" + "=" * 60)
    print("GENERANDO GRÁFICAS...")
    print("=" * 60)
    
    archivos_generados = []
    
    # Individuales
    for año_inicio, año_fin, periodo_str in periodos:
        ruta = crear_grafica_tmax_periodo_cruda(
            df_limpio, año_inicio, año_fin, ruta_carpeta, limites_globales
        )
        if ruta:
            archivos_generados.append(ruta)
    
    # Superpuesta
    ruta = crear_grafica_superpuesta_tmax_cruda(df_limpio, periodos, ruta_carpeta)
    archivos_generados.append(ruta)
    
    # Subplots
    ruta = crear_subplots_tmax_cruda(df_limpio, periodos, ruta_carpeta)
    archivos_generados.append(ruta)
    
    # HISTOGRAMAS
    print("\n" + "=" * 60)
    print("GENERANDO HISTOGRAMAS MENSUALES...")
    print("=" * 60)

    periodos_hist = [
        (1971, 2000, '1971-2000'),
        (1981, 2010, '1981-2010'),
        (1991, 2020, '1991-2020')
    ]
    colores_periodos_hist = ['#FF6B6B', '#008000', '#45B7D1']

    # Calcular bins globales (usando dropna para evitar NaN)
    bins_tmax = np.arange(np.floor(df_limpio['tmax'].dropna().min()), 
                      np.ceil(df_limpio['tmax'].dropna().max()) + 1, 1)
    bins_tmin = np.arange(np.floor(df_limpio['tmin'].dropna().min()), 
                      np.ceil(df_limpio['tmin'].dropna().max()) + 1, 1)

    # Generar histogramas
    generar_histogramas_mensuales(df_limpio, 'tmax', periodos_hist, colores_periodos_hist,
                              ruta_carpeta, bins_global=bins_tmax)
    generar_histogramas_mensuales(df_limpio, 'tmin', periodos_hist, colores_periodos_hist,
                              ruta_carpeta, bins_global=bins_tmin)
    
    # ===== NUEVO: Histogramas de 5 años =====
    print("\n" + "=" * 60)
    print("GENERANDO HISTOGRAMAS DE 5 AÑOS (SIGLO XXI)")
    print("=" * 60)
    
    # Verificar datos del siglo XXI
    df_xxi = df_limpio[df_limpio['año'] >= 2001]
    if len(df_xxi) > 0:
        # Calcular bins específicos para el siglo XXI
        bins_tmax_5a = np.arange(np.floor(df_xxi['tmax'].min()), 
                                 np.ceil(df_xxi['tmax'].max()) + 1, 1)
        bins_tmin_5a = np.arange(np.floor(df_xxi['tmin'].min()), 
                                 np.ceil(df_xxi['tmin'].max()) + 1, 1)
        
        # Generar histogramas de 5 años
        generar_histogramas_mensuales_5a(df_limpio, 'tmax', periodos_5a, colores_periodos_5a,
                                         ruta_carpeta, bins_global=bins_tmax_5a)
        generar_histogramas_mensuales_5a(df_limpio, 'tmin', periodos_5a, colores_periodos_5a,
                                         ruta_carpeta, bins_global=bins_tmin_5a)
    else:
        print("❌ No hay datos del siglo XXI para generar histogramas de 5 años")
        
        
    # 7. Estadísticas resumen
    print("\n" + "=" * 60)
    print("ESTADÍSTICAS RESUMEN")
    print("=" * 60)
    
    for año_inicio, año_fin, periodo_str in periodos:
        mask = (df_limpio['año'] >= año_inicio) & (df_limpio['año'] <= año_fin)
        datos = df_limpio[mask]
        
        if len(datos) > 0:
            años = sorted(datos['año'].unique())
            print(f"\n📊 Período {periodo_str} ({len(años)} años):")
            print(f"   • Media del período: {datos['tmax'].mean():.2f}°C")
            print(f"   • Máxima absoluta: {datos['tmax'].max():.2f}°C")
            print(f"   • Mínima absoluta: {datos['tmax'].min():.2f}°C")
            print(f"   • Desviación estándar: {datos['tmax'].std():.2f}°C")
    
    print("\n" + "=" * 60)
    print("✅ ¡PROCESO COMPLETADO!")
    print("=" * 60)
    print(f"\n📁 Gráficas guardadas en: {ruta_carpeta}")
    print("\n📈 Archivos generados:")
    for archivo in archivos_generados:
        print(f"   • {os.path.basename(archivo)}")

if __name__ == "__main__":
    main()
    
    