import React, { useEffect, useState } from 'react';
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  PieChart,
  Pie,
  Cell,
} from 'recharts';
import {
  Users,
  Camera,
  ClipboardList,
  Clock,
  CheckCircle2,
  AlertTriangle,
  ArrowRight,
  RefreshCw,
} from 'lucide-react';
import { adminApi } from '../../services/api';
import { formatDate, formatPercent } from '../../utils/formatters';
import { Badge, Button, EmptyState, GlassPanel, ProgressBar, Skeleton, StatusPill } from '../ui';

const PIE_COLORS = ['#0F172A', '#F26B5B', '#2E855E', '#D97706', '#0284C7', '#7C3AED', '#DC2626', '#64748B'];

export default function AdminOverview({ onSelectSection, onOverviewLoaded }) {
  const [overview, setOverview] = useState(null);
  const [trend, setTrend] = useState([]);
  const [categories, setCategories] = useState([]);
  const [funnel, setFunnel] = useState([]);
  const [latestWasteReports, setLatestWasteReports] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadData = async () => {
    setLoading(true);
    setError('');
    try {
      const [ov, tr, cat, fn, wr] = await Promise.all([
        adminApi.getOverview(),
        adminApi.getTrend('30d'),
        adminApi.getWasteByCategory(),
        adminApi.getStatusFunnel(),
        adminApi.getWasteReports({ page: 1, limit: 6 }).catch(() => ({ items: [] })),
      ]);
      setOverview(ov);
      setTrend(Array.isArray(tr) ? tr : []);
      setCategories(Array.isArray(cat) ? cat : []);
      setFunnel(Array.isArray(fn) ? fn : []);
      setLatestWasteReports(Array.isArray(wr) ? wr : wr?.items || []);
      onOverviewLoaded?.(ov);
    } catch (err) {
      setError(err.message || 'Failed to load admin overview.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  if (loading) {
    return (
      <div className="admin-kpi-grid">
        {[1, 2, 3, 4].map((i) => (
          <GlassPanel key={i} className="card-pad">
            <Skeleton height={24} width="45%" style={{ marginBottom: 8 }} />
            <Skeleton height={34} width="60%" />
          </GlassPanel>
        ))}
      </div>
    );
  }

  if (error) {
    return (
      <GlassPanel className="card-pad">
        <div className="ui-alert ui-alert-error">{error}</div>
      </GlassPanel>
    );
  }

  const reqStatus = overview?.requests_by_status || {};
  const kpis = [
    { label: 'Total Citizens & Admins', value: overview?.total_users ?? 0, sub: `${overview?.active_users ?? 0} active`, icon: Users, tone: 'navy' },
    { label: 'Waste Reports Scanned', value: overview?.total_reports ?? 0, sub: `${overview?.low_confidence_rate ?? 0}% low-conf`, icon: Camera, tone: 'coral' },
    { label: 'Collection Requests', value: overview?.total_requests ?? 0, sub: `${reqStatus.submitted ?? 0} awaiting review`, icon: ClipboardList, tone: 'amber' },
    { label: 'Mean Completion Time', value: overview?.avg_completion_hours != null ? `${overview.avg_completion_hours}h` : '—', sub: `${reqStatus.completed ?? 0} completed`, icon: Clock, tone: 'eco' },
    { label: 'Model Accuracy (Feedback)', value: overview?.classification_accuracy_from_feedback != null ? `${overview.classification_accuracy_from_feedback}%` : '—', sub: `${overview?.pending_feedback_count ?? 0} pending review`, icon: CheckCircle2, tone: 'eco' },
  ];

  return (
    <div style={{ display: 'grid', gap: '1.5rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}>
        <div>
          <h1 className="page-title" style={{ fontSize: '1.75rem' }}>Operations Overview</h1>
          <p className="text-muted" style={{ fontSize: '0.9rem' }}>
            Real-time municipal collection metrics, classifier telemetry, and priority queue.
          </p>
        </div>
        <Button variant="secondary" size="sm" onClick={loadData}>
          <RefreshCw size={14} />
          <span>Refresh</span>
        </Button>
      </div>

      <div className="admin-kpi-grid">
        {kpis.map((k) => {
          const Icon = k.icon;
          return (
            <GlassPanel key={k.label} className="stat-card">
              <div className="stat-card-top">
                <div className="stat-icon-box"><Icon size={19} /></div>
                <Badge tone={k.tone} dot={false}>{k.sub}</Badge>
              </div>
              <div className="stat-value">{k.value}</div>
              <div className="stat-label">{k.label}</div>
            </GlassPanel>
          );
        })}
      </div>

      <div className="admin-charts-grid">
        <GlassPanel className="card-pad">
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '1rem' }}>
            <h2 style={{ fontSize: '1.05rem', fontWeight: 700 }}>30-Day Activity Trend</h2>
            <Badge tone="navy" dot={false}>Reports vs Requests</Badge>
          </div>
          <div style={{ width: '100%', height: 260 }}>
            <ResponsiveContainer>
              <AreaChart data={trend}>
                <XAxis dataKey="date" tickFormatter={(d) => d.slice(5)} fontSize={11} />
                <YAxis allowDecimals={false} fontSize={11} />
                <Tooltip />
                <Area type="monotone" dataKey="reports_count" name="Scans" stroke="#0F172A" fill="#0F172A" fillOpacity={0.14} />
                <Area type="monotone" dataKey="requests_count" name="Requests" stroke="#F26B5B" fill="#F26B5B" fillOpacity={0.22} />
                <Area type="monotone" dataKey="completed_count" name="Completed" stroke="#2E855E" fill="#2E855E" fillOpacity={0.16} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </GlassPanel>

        <GlassPanel className="card-pad">
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '1rem' }}>
            <h2 style={{ fontSize: '1.05rem', fontWeight: 700 }}>Waste by Category</h2>
            <Badge tone="coral" dot={false}>{categories.length} Categories</Badge>
          </div>
          {categories.length === 0 ? (
            <EmptyState title="No scan data yet" description="Category share appears once scans or requests exist." />
          ) : (
            <div style={{ display: 'grid', gridTemplateColumns: '140px 1fr', gap: '1rem', alignItems: 'center' }}>
              <div style={{ width: 140, height: 180 }}>
                <ResponsiveContainer>
                  <PieChart>
                    <Pie data={categories} dataKey="count" nameKey="waste_type" innerRadius={42} outerRadius={64} paddingAngle={2}>
                      {categories.map((entry, idx) => (
                        <Cell key={entry.waste_type} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                      ))}
                    </Pie>
                    <Tooltip />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <div style={{ display: 'grid', gap: '0.45rem' }}>
                {categories.map((c, idx) => (
                  <div key={c.waste_type} style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.84rem' }}>
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.45rem' }}>
                      <span style={{ width: 10, height: 10, borderRadius: '50%', background: PIE_COLORS[idx % PIE_COLORS.length] }} />
                      {c.waste_type}
                    </span>
                    <strong>{c.count} ({c.percentage}%)</strong>
                  </div>
                ))}
              </div>
            </div>
          )}
        </GlassPanel>
      </div>

      <div className="admin-split-grid">
        <GlassPanel className="card-pad" style={{ display: 'grid', gap: '0.85rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <h2 style={{ fontSize: '1.05rem', fontWeight: 700 }}>Collection Status Funnel</h2>
            <Button variant="ghost" size="sm" onClick={() => onSelectSection?.('requests')}>
              <span>Manage Requests</span>
              <ArrowRight size={14} />
            </Button>
          </div>
          {funnel.map((st) => (
            <div key={st.status} style={{ display: 'grid', gap: '0.3rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.84rem' }}>
                <StatusPill status={st.status} />
                <strong>{st.count} ({st.percentage}%)</strong>
              </div>
              <ProgressBar value={st.percentage} tone={st.status === 'completed' ? 'eco' : st.status === 'rejected' ? 'danger' : 'coral'} />
            </div>
          ))}
        </GlassPanel>

        <GlassPanel className="card-pad" style={{ display: 'grid', gap: '0.85rem', alignContent: 'start' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <h2 style={{ fontSize: '1.05rem', fontWeight: 700 }}>Needs Attention</h2>
            <Badge tone="amber">Priority Queue</Badge>
          </div>

          <div>
            <div className="text-muted" style={{ fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase', marginBottom: '0.4rem' }}>
              Oldest Submitted Pickups
            </div>
            {(overview?.needs_attention?.oldest_submitted || []).length === 0 ? (
              <p className="text-muted" style={{ fontSize: '0.85rem' }}>All submitted pickups have been triaged.</p>
            ) : (
              <div style={{ display: 'grid', gap: '0.45rem' }}>
                {overview.needs_attention.oldest_submitted.map((r) => (
                  <div
                    key={r.id}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      padding: '0.55rem 0.75rem',
                      background: 'var(--cream-50)',
                      borderRadius: 'var(--radius-sm)',
                      border: 'var(--glass-border)',
                      fontSize: '0.84rem',
                    }}
                  >
                    <span><strong>CR-{r.id}</strong> · {r.waste_type} · {r.location}</span>
                    <span className="text-muted">{formatDate(r.requested_at)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div>
            <div className="text-muted" style={{ fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase', marginBottom: '0.4rem' }}>
              Recent Low-Confidence Scans
            </div>
            {(overview?.needs_attention?.low_confidence_reports || []).length === 0 ? (
              <p className="text-muted" style={{ fontSize: '0.85rem' }}>No low-confidence scans flagged.</p>
            ) : (
              <div style={{ display: 'grid', gap: '0.45rem' }}>
                {overview.needs_attention.low_confidence_reports.map((wr) => (
                  <div
                    key={wr.id}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      padding: '0.55rem 0.75rem',
                      background: 'var(--amber-100)',
                      borderRadius: 'var(--radius-sm)',
                      fontSize: '0.84rem',
                    }}
                  >
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
                      <AlertTriangle size={14} />
                      Report #{wr.id} · {wr.fine_class || wr.waste_type}
                    </span>
                    <strong>{formatPercent(wr.confidence)}</strong>
                  </div>
                ))}
              </div>
            )}
          </div>
        </GlassPanel>
      </div>

      <GlassPanel className="card-pad">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.9rem' }}>
          <h2 style={{ fontSize: '1.05rem', fontWeight: 700 }}>Latest Collection Requests</h2>
          <Button variant="secondary" size="sm" onClick={() => onSelectSection?.('requests')}>
            Open Dispatch Queue
          </Button>
        </div>
        {(overview?.latest_requests || []).length === 0 ? (
          <EmptyState title="No requests yet" description="Citizen collection requests will appear here." />
        ) : (
          <div style={{ display: 'grid', gap: '0.5rem' }}>
            {overview.latest_requests.map((r) => (
              <div
                key={r.id}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  gap: '0.5rem',
                  padding: '0.65rem 0.85rem',
                  borderRadius: 'var(--radius-sm)',
                  background: 'var(--cream-50)',
                  border: 'var(--glass-border)',
                  cursor: 'pointer',
                }}
                onClick={() => onSelectSection?.('requests')}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flexWrap: 'wrap' }}>
                  <strong>CR-{r.id}</strong>
                  <Badge tone="navy" dot={false}>{r.waste_type}</Badge>
                  <span style={{ fontSize: '0.88rem' }}>{r.location}</span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                  <span className="text-muted" style={{ fontSize: '0.8rem' }}>{formatDate(r.requested_at)}</span>
                  <StatusPill status={r.status} />
                </div>
              </div>
            ))}
          </div>
        )}
      </GlassPanel>

      <GlassPanel className="card-pad">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.9rem' }}>
          <h2 style={{ fontSize: '1.05rem', fontWeight: 700 }}>Latest Waste Report Cases (AI Scans)</h2>
          <Button variant="secondary" size="sm" onClick={() => onSelectSection?.('reports')}>
            View All Waste Reports
          </Button>
        </div>
        {latestWasteReports.length === 0 ? (
          <EmptyState title="No waste report cases yet" description="Citizen AI waste scans and reports will appear here." />
        ) : (
          <div style={{ display: 'grid', gap: '0.5rem' }}>
            {latestWasteReports.map((rep) => (
              <div
                key={rep.id}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  gap: '0.5rem',
                  padding: '0.65rem 0.85rem',
                  borderRadius: 'var(--radius-sm)',
                  background: 'var(--cream-50)',
                  border: 'var(--glass-border)',
                  cursor: 'pointer',
                }}
                onClick={() => onSelectSection?.('reports')}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', flexWrap: 'wrap' }}>
                  <strong>WR-{rep.id}</strong>
                  <Badge tone={rep.is_low_confidence ? 'amber' : 'eco'} dot={false}>
                    {rep.waste_type || 'Other'}
                  </Badge>
                  <span style={{ fontSize: '0.88rem' }}>
                    {rep.fine_class || 'Unclassified'} {rep.india_bin ? `· ${rep.india_bin}` : ''}
                  </span>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                  <span className="text-muted" style={{ fontSize: '0.8rem' }}>{formatDate(rep.created_at)}</span>
                  <Badge tone={rep.is_low_confidence ? 'amber' : 'navy'} dot={false}>
                    {formatPercent(rep.confidence)}
                  </Badge>
                </div>
              </div>
            ))}
          </div>
        )}
      </GlassPanel>
    </div>
  );
}
