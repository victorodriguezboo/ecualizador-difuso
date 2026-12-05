"""Gráficas de la vista (Plotly: se puede pasar el ratón por encima para ver cada valor).

Colores: azul de sistema para lo que importa (lo que usa o decide el sistema) y gris para lo de
referencia (lo medido en bruto, el objetivo, el volumen fijo). Además del color, cada serie se
distingue por el trazo (continuo, punteado, discontinuo) y por la leyenda.
"""
import numpy as np
import plotly.graph_objects as go

from modelo.motor_difuso import MF, UNIV, curva

VERDE, VERDE_RELLENO = '#0A84FF', 'rgba(10,132,255,.25)'
TINTA, SUAVE, GRIS, GRIS_CLARO, REJILLA = '#F5F5F7', '#A1A1A6', '#8E8E93', '#55555B', 'rgba(255,255,255,.08)'
NOMBRE = {'dia': 'día'}
FUENTE = '-apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", Roboto, sans-serif'


def _base(fig, alto, titulo_y=None, rango_y=None, titulo_x=None):
    fig.update_layout(
        height=alto, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family=FUENTE, size=13, color=SUAVE), hovermode='x unified', separators=', ',
        hoverlabel=dict(bgcolor='#2C2C31', bordercolor=REJILLA, font=dict(family=FUENTE, color=TINTA)),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='left', x=0, font=dict(color=TINTA)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=True, linecolor=REJILLA, ticks='', title=titulo_x)
    fig.update_yaxes(gridcolor=REJILLA, zeroline=False, showline=False, title=titulo_y, range=rango_y)
    return fig


def evolucion_ruido(t, medido, suavizado):
    fig = go.Figure()
    fig.add_scatter(x=t, y=medido, name='medido', line=dict(color=GRIS_CLARO, width=1.5),
                    hovertemplate='%{y:.1f} dB')
    fig.add_scatter(x=t, y=suavizado, name='suavizado (lo que usa el motor)', line=dict(color=VERDE, width=2.5),
                    hovertemplate='%{y:.1f} dB')
    return _base(fig, 250, 'Ruido (dB)', [min(30, np.min(medido) - 3), max(95, np.max(medido) + 3)])


def evolucion_volumen(t, objetivo, aplicado, fijo, minimo=None, mediodia=None):
    fig = go.Figure()
    if mediodia is not None:
        fig.add_scatter(x=t, y=mediodia, name='el mismo caso a las 12:00', line=dict(color=GRIS_CLARO, width=2),
                        hovertemplate='%{y:.1f} %')
    if minimo is not None:
        fig.add_scatter(x=t, y=minimo, name='mínimo para oírse', line=dict(color='#FF9F0A', width=1.5),
                        hovertemplate='%{y:.1f} %')
    fig.add_scatter(x=t, y=[fijo] * len(t), name='sin sistema', line=dict(color=GRIS, width=1.5, dash='dash'),
                    hovertemplate='%{y:.0f} %')
    fig.add_scatter(x=t, y=objetivo, name='objetivo', line=dict(color=GRIS, width=2, dash='dot'),
                    hovertemplate='%{y:.1f} %')
    fig.add_scatter(x=t, y=aplicado, name='volumen aplicado', line=dict(color=VERDE, width=3),
                    fill='tozeroy', fillcolor='rgba(10,132,255,.10)', hovertemplate='%{y:.1f} %')
    return _base(fig, 290, 'Volumen (%)', [0, 100], 'Tiempo (s)')


def pertenencia(var, x, grados, alto=230):
    """Las etiquetas de una variable, con el valor actual marcado y sus grados."""
    u = UNIV[var]
    fig = go.Figure()
    for i, et in enumerate(MF[var]):
        y = curva(var, et)
        activa = grados.get(et, 0) > 0
        fig.add_scatter(x=u, y=y, mode='lines', name=et, showlegend=False, hoverinfo='skip',
                        line=dict(color=VERDE if activa else GRIS_CLARO, width=2.2 if activa else 1.5))
        cima = float(np.mean(u[y >= y.max() - 1e-9]))
        if var == 'hora' and et == 'madrugada':
            cima = 3.0                                   # la madrugada da la vuelta (22-24 h y 0-8 h)
        fig.add_annotation(x=cima, y=1.1 if i % 2 == 0 else 1.24, text=NOMBRE.get(et, et), showarrow=False,
                           font=dict(size=11, color=TINTA if activa else GRIS))
    fig.add_vline(x=x, line=dict(color=TINTA, width=1.5))
    marcados = []
    for et, g in sorted(grados.items(), key=lambda kv: -kv[1]):
        if g > 0:
            junto = any(abs(g - m) < 0.12 for m in marcados)    # dos puntos casi a la misma altura
            marcados.append(g)
            g_txt = f'{g:.2f}'.replace('.', ',')
            fig.add_scatter(x=[x], y=[g], mode='markers', showlegend=False, hovertemplate=f'{NOMBRE.get(et, et)}: {g_txt}<extra></extra>',
                            marker=dict(size=11, color=VERDE, line=dict(color='#16161A', width=2)))
            fig.add_annotation(x=x, y=g, text=f'<b>{g_txt}</b>', showarrow=False, xanchor='right' if junto else 'left',
                               xshift=-9 if junto else 9, yshift=-9,
                               font=dict(size=12, color=TINTA))
    fig = _base(fig, alto, rango_y=[0, 1.34])
    fig.update_yaxes(tickvals=[0, .5, 1])
    fig.update_layout(hovermode='closest')
    return fig


def salida(var, agregada, centroide, unidad, alto=230):
    """La figura agregada (máximo de las salidas recortadas) y su centroide."""
    u = UNIV[var]
    fig = go.Figure()
    for et in MF[var]:
        fig.add_scatter(x=u, y=curva(var, et), mode='lines', showlegend=False, hoverinfo='skip',
                        line=dict(color=GRIS_CLARO, width=1.2, dash='dot'))
    fig.add_scatter(x=u, y=agregada, mode='lines', showlegend=False, hoverinfo='skip', fill='tozeroy',
                    fillcolor=VERDE_RELLENO, line=dict(color=VERDE, width=2))
    fig.add_vline(x=centroide, line=dict(color=TINTA, width=2))
    derecha = centroide > (u[0] + u[-1]) / 2
    fig.add_annotation(x=centroide, y=1.12, text=f'<b>centroide = {centroide:.1f} {unidad}</b>'.replace('.', ','),
                       showarrow=False, xanchor='right' if derecha else 'left', xshift=-6 if derecha else 6,
                       font=dict(size=12, color=TINTA))
    fig = _base(fig, alto, rango_y=[0, 1.22])
    fig.update_yaxes(tickvals=[0, .5, 1])
    return fig


def evolucion_graves(t, graves):
    fig = go.Figure()
    fig.add_scatter(x=t, y=[0] * len(t), name='sin sistema (0 dB)', line=dict(color=GRIS, width=1.5, dash='dash'),
                    hovertemplate='%{y:.0f} dB')
    fig.add_scatter(x=t, y=graves, name='realce de graves aplicado', line=dict(color=VERDE, width=3),
                    hovertemplate='%{y:+.1f} dB')
    return _base(fig, 220, 'Graves (dB)', [-7, 13], 'Tiempo (s)')
