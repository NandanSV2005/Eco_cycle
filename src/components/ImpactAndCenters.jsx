import React, { useEffect, useMemo, useRef, useState } from 'react';
import L from 'leaflet';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  Cell,
} from 'recharts';
import {
  Leaf,
  Wind,
  Recycle,
  Camera,
  MapPin,
  Clock,
  Navigation,
  Sparkles,
  CheckCircle2,
  Truck,
} from 'lucide-react';
import { collectionApi, wasteApi } from '../services/api';
import { Badge, Button, EmptyState, GlassPanel, Skeleton } from './ui';

const CATEGORY_COLORS = {
  Plastic: '#0284C7',
  Paper: '#2563EB',
  Glass: '#0D9488',
  Metal: '#4F46E5',
  Organic: '#2E855E',
  'E-Waste': '#D97706',
  Hazardous: '#DC2626',
  Other: '#64748B',
};

// Conservative estimated CO2e saved (kg) per diverted item by waste stream
const CO2_SAVED_PER_ITEM_KG = {
  Plastic: 0.45,
  Paper: 0.65,
  Glass: 0.35,
  Metal: 1.15,
  Organic: 0.50,
  'E-Waste': 2.40,
  Hazardous: 0.80,
  Other: 0.15,
};

const RECYCLING_CENTERS = [
  {
    id: 'dwcc-indiranagar',
    name: 'BBMP Dry Waste Collection Centre — Indiranagar',
    type: 'Dry Waste & Recyclables',
    address: '100 Feet Road, HAL 2nd Stage, Indiranagar, Bengaluru 560038',
    hours: 'Mon–Sat · 8:00 AM – 6:00 PM',
    accepts: ['Plastic', 'Paper', 'Glass', 'Metal'],
    lat: 12.9784,
    lng: 77.6408,
    phone: '+91 80 2297 5803',
  },
  {
    id: 'dwcc-koramangala',
    name: 'Koramangala Eco-Hub & Material Recovery Facility',
    type: 'Dry Waste & Composting',
    address: '4th Block, Near BDA Complex, Koramangala, Bengaluru 560034',
    hours: 'Mon–Sun · 7:30 AM – 6:30 PM',
    accepts: ['Plastic', 'Paper', 'Glass', 'Metal', 'Organic'],
    lat: 12.9352,
    lng: 77.6245,
    phone: '+91 80 2553 4120',
  },
  {
    id: 'ewaste-mgroad',
    name: 'Saahas Zero Waste — Authorized E-Waste Drop-Off',
    type: 'E-Waste & Batteries',
    address: 'Church Street / MG Road Metro Concourse, Bengaluru 560001',
    hours: 'Tue–Sun · 10:00 AM – 7:00 PM',
    accepts: ['E-Waste', 'Hazardous'],
    lat: 12.9756,
    lng: 77.6066,
    phone: '+91 80 4123 7890',
  },
  {
    id: 'dwcc-jayanagar',
    name: 'Jayanagar 4th Block Compost & Glass Bank',
    type: 'Organic & Glass Recovery',
    address: '11th Main, 4th Block, Jayanagar, Bengaluru 560011',
    hours: 'Mon–Sat · 8:00 AM – 5:30 PM',
    accepts: ['Organic', 'Glass', 'Paper'],
    lat: 12.9299,
    lng: 77.5838,
    phone: '+91 80 2663 9012',
  },
  {
    id: 'haz-peenya',
    name: 'KSPCB Authorized Hazardous & Chemical Drop-Off',
    type: 'Hazardous & Biomedical',
    address: 'Phase II Industrial Area, Peenya, Bengaluru 560058',
    hours: 'Mon–Fri · 9:00 AM – 5:00 PM',
    accepts: ['Hazardous', 'E-Waste'],
    lat: 13.0285,
    lng: 77.5197,
    phone: '+91 80 2839 4411',
  },
  {
    id: 'dwcc-whitefield',
    name: 'Whitefield Rising Community Recycling Point',
    type: 'Multi-Stream Drop-Off',
    address: 'ITPL Main Road, Brookefield, Whitefield, Bengaluru 560066',
    hours: 'Mon–Sat · 8:30 AM – 6:30 PM',
    accepts: ['Plastic', 'Paper', 'Glass', 'Metal', 'E-Waste'],
    lat: 12.9698,
    lng: 77.7499,
    phone: '+91 80 2845 3300',
  },
];

export default function ImpactAndCenters({ onNavigate }) {
  const [loading, setLoading] = useState(true);
  const [reports, setReports] = useState([]);
  const [collections, setCollections] = useState([]);
  const [selectedStream, setSelectedStream] = useState('All');
  const [activeCenterId, setActiveCenterId] = useState(RECYCLING_CENTERS[0].id);

  const mapRef = useRef(null);
  const mapInstanceRef = useRef(null);
  const markersRef = useRef([]);

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      try {
        const [repRes, colRes] = await Promise.all([
          wasteApi.getReports({ page: 1, limit: 100 }).catch(() => ({ items: [] })),
          collectionApi.getAll({ page: 1, limit: 100 }).catch(() => ({ items: [] })),
        ]);
        if (!active) return;
        setReports(Array.isArray(repRes) ? repRes : repRes?.items || []);
        setCollections(Array.isArray(colRes) ? colRes : colRes?.items || []);
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  const impactSummary = useMemo(() => {
    const counts = {};
    let totalCo2 = 0;
    let recyclableCount = 0;

    reports.forEach((r) => {
      const wt = r.waste_type || 'Other';
      counts[wt] = (counts[wt] || 0) + 1;
      totalCo2 += CO2_SAVED_PER_ITEM_KG[wt] ?? 0.2;
      if (['Plastic', 'Paper', 'Glass', 'Metal', 'Organic'].includes(wt)) {
        recyclableCount += 1;
      }
    });

    const chartData = Object.entries(counts)
      .map(([name, count]) => ({
        name,
        count,
        color: CATEGORY_COLORS[name] || '#64748B',
      }))
      .sort((a, b) => b.count - a.count);

    const completedPickups = collections.filter(
      (c) => String(c.status).toLowerCase() === 'completed'
    ).length;

    const diversionRate =
      reports.length > 0 ? Math.round((recyclableCount / reports.length) * 100) : 0;

    return {
      totalScans: reports.length,
      totalCo2: totalCo2.toFixed(1),
      diversionRate,
      completedPickups,
      chartData,
    };
  }, [reports, collections]);

  const filteredCenters = useMemo(() => {
    if (selectedStream === 'All') return RECYCLING_CENTERS;
    return RECYCLING_CENTERS.filter((c) => c.accepts.includes(selectedStream));
  }, [selectedStream]);

  useEffect(() => {
    if (!mapRef.current || mapInstanceRef.current) return;
    const map = L.map(mapRef.current).setView([12.9716, 77.5946], 11);
    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
    }).addTo(map);
    mapInstanceRef.current = map;

    return () => {
      map.remove();
      mapInstanceRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map) return;

    markersRef.current.forEach((m) => m.remove());
    markersRef.current = [];

    filteredCenters.forEach((center) => {
      const isActive = center.id === activeCenterId;
      const icon = L.divIcon({
        className: 'ecocycle-center-pin',
        html: `<div style="
          width:${isActive ? 28 : 22}px;
          height:${isActive ? 28 : 22}px;
          border-radius:50%;
          background:${isActive ? '#F26B5B' : '#2E855E'};
          border:3px solid #FFFFFF;
          box-shadow:0 3px 10px rgba(15,23,42,0.35);
        "></div>`,
        iconSize: [isActive ? 28 : 22, isActive ? 28 : 22],
        iconAnchor: [isActive ? 14 : 11, isActive ? 14 : 11],
      });

      const marker = L.marker([center.lat, center.lng], { icon })
        .addTo(map)
        .bindPopup(
          `<strong>${center.name}</strong><br/><span style="font-size:12px;">${center.address}</span><br/><span style="font-size:11px;color:#2E855E;">Accepts: ${center.accepts.join(', ')}</span>`
        );

      marker.on('click', () => setActiveCenterId(center.id));
      markersRef.current.push(marker);
    });
  }, [filteredCenters, activeCenterId]);

  const focusCenter = (center) => {
    setActiveCenterId(center.id);
    if (mapInstanceRef.current) {
      mapInstanceRef.current.setView([center.lat, center.lng], 13, { animate: true });
    }
  };

  return (
    <section className="page-section">
      <div className="container">
        <div className="page-header-row">
          <div>
            <Badge tone="eco" style={{ marginBottom: '0.65rem' }}>
              <Sparkles size={13} />
              <span>Personal Impact & Drop-Off Locator</span>
            </Badge>
            <h1 className="page-title">Your Impact & Recycling Centers</h1>
            <p className="subheading" style={{ marginTop: '0.35rem', maxWidth: 640 }}>
              Track your personal waste diversion footprint and locate authorized Bengaluru BBMP drop-off points nearby.
            </p>
          </div>
          <Button variant="coral" onClick={() => onNavigate?.('Waste Scanner')}>
            <Camera size={16} />
            <span>Scan Another Item</span>
          </Button>
        </div>

        {/* Personal Impact KPI Cards */}
        <div className="stats-grid" style={{ marginBottom: '1.5rem' }}>
          <GlassPanel className="stat-card">
            <div className="stat-card-top">
              <div className="stat-icon-box">
                <Camera size={20} />
              </div>
              <Badge tone="coral" dot={false}>Scans</Badge>
            </div>
            {loading ? (
              <Skeleton height={30} width={70} />
            ) : (
              <div>
                <div className="stat-value">{impactSummary.totalScans}</div>
                <div className="stat-label">Items Identified</div>
              </div>
            )}
          </GlassPanel>

          <GlassPanel className="stat-card">
            <div className="stat-card-top">
              <div className="stat-icon-box">
                <Wind size={20} />
              </div>
              <Badge tone="eco" dot={false}>CO₂ Saved</Badge>
            </div>
            {loading ? (
              <Skeleton height={30} width={90} />
            ) : (
              <div>
                <div className="stat-value">{impactSummary.totalCo2} kg</div>
                <div className="stat-label">Estimated CO₂e Prevented</div>
              </div>
            )}
          </GlassPanel>

          <GlassPanel className="stat-card">
            <div className="stat-card-top">
              <div className="stat-icon-box">
                <Recycle size={20} />
              </div>
              <Badge tone="blue" dot={false}>Diversion</Badge>
            </div>
            {loading ? (
              <Skeleton height={30} width={80} />
            ) : (
              <div>
                <div className="stat-value">{impactSummary.diversionRate}%</div>
                <div className="stat-label">Recyclable / Compostable Share</div>
              </div>
            )}
          </GlassPanel>

          <GlassPanel className="stat-card">
            <div className="stat-card-top">
              <div className="stat-icon-box">
                <CheckCircle2 size={20} />
              </div>
              <Badge tone="navy" dot={false}>Pickups</Badge>
            </div>
            {loading ? (
              <Skeleton height={30} width={70} />
            ) : (
              <div>
                <div className="stat-value">{impactSummary.completedPickups}</div>
                <div className="stat-label">Completed Collections</div>
              </div>
            )}
          </GlassPanel>
        </div>

        {/* Category Breakdown Chart */}
        <GlassPanel className="card-pad" style={{ marginBottom: '2rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem', flexWrap: 'wrap', gap: '0.5rem' }}>
            <div>
              <h2 style={{ fontSize: '1.1rem', fontWeight: 700 }}>Your Scanned Waste Breakdown</h2>
              <p className="text-muted" style={{ fontSize: '0.86rem' }}>
                Distribution of your AI-identified items across canonical waste categories.
              </p>
            </div>
            <Badge tone="eco" dot={false}>
              <Leaf size={13} />
              <span>Live from your scan history</span>
            </Badge>
          </div>

          {loading ? (
            <Skeleton height={220} width="100%" />
          ) : impactSummary.chartData.length === 0 ? (
            <EmptyState
              icon={Camera}
              title="No scans recorded yet"
              description="Scan your first waste item to see your category breakdown and estimated CO₂ savings."
              action={
                <Button variant="primary" onClick={() => onNavigate?.('Waste Scanner')}>
                  Start Scanning
                </Button>
              }
            />
          ) : (
            <div style={{ width: '100%', height: 240 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={impactSummary.chartData} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                  <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#475569' }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 12, fill: '#475569' }} />
                  <Tooltip
                    formatter={(value) => [`${value} item(s)`, 'Scanned']}
                    contentStyle={{
                      borderRadius: '10px',
                      border: '1px solid rgba(15,23,42,0.1)',
                      boxShadow: '0 8px 24px rgba(15,23,42,0.08)',
                    }}
                  />
                  <Bar dataKey="count" radius={[8, 8, 0, 0]} maxBarSize={56}>
                    {impactSummary.chartData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </GlassPanel>

        {/* Nearby Recycling Centers & Drop-Off Points */}
        <div style={{ marginBottom: '1rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
          <div>
            <h2 style={{ fontSize: '1.25rem', fontWeight: 700 }}>Nearby Recycling Centers & Drop-Off Points</h2>
            <p className="text-muted" style={{ fontSize: '0.88rem' }}>
              Filter by material stream to find an authorized BBMP Dry Waste Collection Centre or E-Waste hub.
            </p>
          </div>
          <div style={{ display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
            {['All', 'Plastic', 'Paper', 'Glass', 'Metal', 'Organic', 'E-Waste', 'Hazardous'].map((stream) => (
              <Button
                key={stream}
                size="sm"
                variant={selectedStream === stream ? 'primary' : 'secondary'}
                onClick={() => setSelectedStream(stream)}
              >
                {stream}
              </Button>
            ))}
          </div>
        </div>

        <div className="scanner-grid">
          <GlassPanel className="card-pad" style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            <div
              ref={mapRef}
              style={{
                width: '100%',
                height: 390,
                borderRadius: 'var(--radius-md)',
                border: 'var(--glass-border-strong)',
                zIndex: 1,
              }}
              aria-label="Map of nearby recycling centers and drop-off points"
            />
            <p className="text-muted" style={{ fontSize: '0.82rem' }}>
              Click any pin or center card to focus the map. Need doorstep pickup instead?{' '}
              <button
                type="button"
                onClick={() => onNavigate?.('Report Waste')}
                style={{
                  background: 'none',
                  border: 'none',
                  color: 'var(--eco-700)',
                  fontWeight: 600,
                  cursor: 'pointer',
                  textDecoration: 'underline',
                  padding: 0,
                }}
              >
                Schedule a pickup
              </button>
              .
            </p>
          </GlassPanel>

          <div style={{ display: 'grid', gap: '0.85rem', maxHeight: 440, overflowY: 'auto', paddingRight: '0.2rem' }}>
            {filteredCenters.map((center) => {
              const isSelected = center.id === activeCenterId;
              return (
                <GlassPanel
                  key={center.id}
                  className="card-pad"
                  style={{
                    cursor: 'pointer',
                    borderColor: isSelected ? 'var(--eco-500)' : undefined,
                    boxShadow: isSelected ? '0 0 0 2px rgba(46, 133, 94, 0.16)' : undefined,
                  }}
                  onClick={() => focusCenter(center)}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: '0.5rem', marginBottom: '0.35rem' }}>
                    <h3 style={{ fontSize: '0.98rem', fontWeight: 700, margin: 0 }}>{center.name}</h3>
                    <Badge tone="eco" dot={false}>{center.type}</Badge>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.84rem', color: 'var(--text-secondary)', marginBottom: '0.25rem' }}>
                    <MapPin size={14} style={{ flexShrink: 0 }} />
                    <span>{center.address}</span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', fontSize: '0.82rem', color: 'var(--text-muted)', marginBottom: '0.6rem' }}>
                    <Clock size={14} style={{ flexShrink: 0 }} />
                    <span>{center.hours}</span>
                  </div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
                    <div style={{ display: 'flex', gap: '0.35rem', flexWrap: 'wrap' }}>
                      {center.accepts.map((mat) => (
                        <Badge key={mat} tone="navy" dot={false}>
                          {mat}
                        </Badge>
                      ))}
                    </div>
                    <a
                      href={`https://www.google.com/maps/search/?api=1&query=${center.lat},${center.lng}`}
                      target="_blank"
                      rel="noopener noreferrer"
                      onClick={(e) => e.stopPropagation()}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '0.3rem',
                        fontSize: '0.82rem',
                        fontWeight: 600,
                        color: 'var(--eco-700)',
                        textDecoration: 'none',
                      }}
                    >
                      <Navigation size={13} />
                      <span>Directions</span>
                    </a>
                  </div>
                </GlassPanel>
              );
            })}
            {filteredCenters.length === 0 && (
              <GlassPanel className="card-pad">
                <EmptyState
                  icon={Truck}
                  title="No drop-off center matches this filter"
                  description="Try another stream or schedule a doorstep collection request."
                />
              </GlassPanel>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
