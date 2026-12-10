import React, { useState, useEffect, useRef } from 'react';
import L from 'leaflet';
import {
  MapPin,
  Navigation,
  CheckCircle2,
  AlertCircle,
  Sparkles,
  ArrowRight,
  RotateCcw,
  FileText,
} from 'lucide-react';
import { collectionApi } from '../services/api';
import { createCoralPinIcon } from '../utils/leafletHelpers';
import {
  Badge,
  Button,
  GlassPanel,
  Input,
  Mascot,
  Select,
  Textarea,
} from './ui';

const DEFAULT_CENTER = [12.9716, 77.5946]; // Bengaluru

export default function ReportWaste({ initialData, onViewMyReports }) {
  const [wasteType, setWasteType] = useState(initialData?.wasteType || 'Plastic');
  const [quantity, setQuantity] = useState('Medium (1–2 bags)');
  const [location, setLocation] = useState(initialData?.location || '');
  const [additionalNotes, setAdditionalNotes] = useState(initialData?.description || '');
  const [wasteReportId, setWasteReportId] = useState(initialData?.wasteReportId || null);
  const [preferredDate, setPreferredDate] = useState(() => {
    const tomorrow = new Date(Date.now() + 86400000);
    return tomorrow.toISOString().split('T')[0];
  });
  const [timeSlot, setTimeSlot] = useState('Morning (8:00 AM – 11:00 AM)');
  const [coords, setCoords] = useState({ lat: null, lng: null });
  const [geoStatus, setGeoStatus] = useState('');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [submittedReq, setSubmittedReq] = useState(null);
  const [errorMessage, setErrorMessage] = useState('');

  const mapContainerRef = useRef(null);
  const mapInstanceRef = useRef(null);
  const markerRef = useRef(null);

  useEffect(() => {
    if (initialData) {
      if (initialData.wasteType) setWasteType(initialData.wasteType);
      if (initialData.description) setAdditionalNotes(initialData.description);
      if (initialData.wasteReportId) setWasteReportId(initialData.wasteReportId);
      if (initialData.location) setLocation(initialData.location);
    }
  }, [initialData]);

  // Initialize Leaflet pin-picker map
  useEffect(() => {
    if (!mapContainerRef.current || mapInstanceRef.current || submittedReq) return undefined;

    const map = L.map(mapContainerRef.current, {
      center: DEFAULT_CENTER,
      zoom: 12,
      scrollWheelZoom: false,
    });

    L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors',
      maxZoom: 19,
    }).addTo(map);

    map.on('click', (e) => {
      const { lat, lng } = e.latlng;
      const roundedLat = Number(lat.toFixed(6));
      const roundedLng = Number(lng.toFixed(6));
      setCoords({ lat: roundedLat, lng: roundedLng });
      setGeoStatus(`Pinned at ${roundedLat}, ${roundedLng}`);
    });

    mapInstanceRef.current = map;
    return () => {
      map.remove();
      mapInstanceRef.current = null;
      markerRef.current = null;
    };
  }, [submittedReq]);

  // Update marker whenever coords change
  useEffect(() => {
    const map = mapInstanceRef.current;
    if (!map) return;
    if (coords.lat !== null && coords.lng !== null) {
      if (markerRef.current) {
        markerRef.current.setLatLng([coords.lat, coords.lng]);
      } else {
        markerRef.current = L.marker([coords.lat, coords.lng], {
          icon: createCoralPinIcon(),
        }).addTo(map);
      }
      map.setView([coords.lat, coords.lng], Math.max(map.getZoom(), 14));
    } else if (markerRef.current) {
      markerRef.current.remove();
      markerRef.current = null;
    }
  }, [coords]);

  const handleUseMyLocation = () => {
    if (!navigator.geolocation) {
      setGeoStatus('Geolocation is not supported by your browser. Click on the map to drop a pin.');
      return;
    }
    setGeoStatus('Locating...');
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const lat = Number(pos.coords.latitude.toFixed(6));
        const lng = Number(pos.coords.longitude.toFixed(6));
        setCoords({ lat, lng });
        setGeoStatus(`GPS locked: ${lat}, ${lng}`);
        if (!location.trim()) {
          setLocation(`GPS Location (${lat.toFixed(4)}, ${lng.toFixed(4)})`);
        }
      },
      () => {
        setGeoStatus('Unable to read GPS. You can click directly on the map to set a pin.');
      },
      { enableHighAccuracy: true, timeout: 8000 }
    );
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setErrorMessage('');
    const cleanLocation = location.trim();
    if (cleanLocation.length < 3) {
      setErrorMessage('Please enter a street address or landmark (at least 3 characters).');
      return;
    }

    setIsSubmitting(true);
    try {
      const slotNote = preferredDate ? `Preferred Slot: ${preferredDate} • ${timeSlot}` : `Preferred Slot: ${timeSlot}`;
      const combinedNotes = [slotNote, additionalNotes.trim()].filter(Boolean).join('\n');

      const created = await collectionApi.create({
        waste_report_id: wasteReportId || null,
        waste_type: wasteType,
        quantity,
        location: cleanLocation,
        additional_notes: combinedNotes || null,
        lat: coords.lat,
        lng: coords.lng,
      });
      setSubmittedReq(created);
    } catch (err) {
      setErrorMessage(err.message || 'Failed to submit collection request.');
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleReset = () => {
    setSubmittedReq(null);
    setWasteReportId(null);
    setLocation('');
    setAdditionalNotes('');
    setCoords({ lat: null, lng: null });
    setGeoStatus('');
    setErrorMessage('');
  };

  if (submittedReq) {
    return (
      <section className="page-section">
        <div className="container" style={{ maxWidth: 680 }}>
          <GlassPanel className="card-pad" style={{ textAlign: 'center', padding: '2.5rem 2rem' }}>
            <div style={{ display: 'flex', justifyContent: 'center', marginBottom: '1rem' }}>
              <Mascot state="success" size={88} />
            </div>
            <Badge tone="eco" style={{ marginBottom: '0.85rem' }}>
              <CheckCircle2 size={14} />
              <span>Pickup Request Submitted</span>
            </Badge>
            <h1 className="page-title" style={{ marginBottom: '0.5rem' }}>
              Request CR-{submittedReq.id} Logged
            </h1>
            <p className="text-muted" style={{ maxWidth: 480, margin: '0 auto 1.5rem' }}>
              Municipal dispatch has received your <strong>{submittedReq.waste_type}</strong> pickup
              request at <strong>{submittedReq.location}</strong>. Track live status transitions in My Reports.
            </p>
            <div style={{ display: 'flex', justifyContent: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
              <Button variant="primary" onClick={() => onViewMyReports?.(`CR-${submittedReq.id}`)}>
                <FileText size={16} />
                <span>Track in My Reports</span>
                <ArrowRight size={16} />
              </Button>
              <Button variant="secondary" onClick={handleReset}>
                <RotateCcw size={16} />
                <span>Submit Another Request</span>
              </Button>
            </div>
          </GlassPanel>
        </div>
      </section>
    );
  }

  return (
    <section className="page-section">
      <div className="container" style={{ maxWidth: 960 }}>
        <div className="page-header">
          <Badge tone="coral">
            <Sparkles size={13} />
            <span>Municipal Pickup Dispatch</span>
          </Badge>
          <h1 className="page-title" style={{ marginTop: '0.65rem' }}>
            Request Waste Collection
          </h1>
          <p className="page-subtitle">
            Schedule doorstep or street-hotspot pickup. Optionally attach GPS coordinates so dispatchers can locate the site on the live map.
          </p>
        </div>

        {wasteReportId && (
          <div className="ui-alert ui-alert-success" style={{ marginBottom: '1.25rem' }}>
            <CheckCircle2 size={18} style={{ flexShrink: 0 }} />
            <span>
              Linked to AI Scan Report <strong>#{wasteReportId}</strong> ({wasteType}). Waste category will match your verified scan.
            </span>
          </div>
        )}

        {errorMessage && (
          <div className="ui-alert ui-alert-error" style={{ marginBottom: '1.25rem' }} role="alert">
            <AlertCircle size={18} style={{ flexShrink: 0 }} />
            <span>{errorMessage}</span>
          </div>
        )}

        <div className="scanner-grid">
          <GlassPanel className="card-pad">
            <form onSubmit={handleSubmit} style={{ display: 'grid', gap: '1.05rem' }} noValidate>
              <Select
                label="Waste Category"
                required
                value={wasteType}
                disabled={Boolean(wasteReportId)}
                onChange={(e) => setWasteType(e.target.value)}
                options={[
                  'Plastic',
                  'Organic',
                  'Paper',
                  'Glass',
                  'Metal',
                  'E-Waste',
                  'Hazardous',
                  'Other',
                ]}
              />

              <Select
                label="Estimated Quantity / Priority"
                value={quantity}
                onChange={(e) => setQuantity(e.target.value)}
                options={[
                  'Low (1 small bag / single item)',
                  'Medium (1–2 bags)',
                  'High (3+ bags / bulky pile)',
                ]}
              />

              <Input
                label="Pickup Address or Landmark"
                required
                icon={MapPin}
                placeholder="e.g., 12th Main Indiranagar, near Metro Pillar 45"
                value={location}
                onChange={(e) => setLocation(e.target.value)}
              />

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: '0.85rem' }}>
                <Input
                  label="Preferred Pickup Date"
                  type="date"
                  min={new Date().toISOString().split('T')[0]}
                  value={preferredDate}
                  onChange={(e) => setPreferredDate(e.target.value)}
                />
                <Select
                  label="Preferred Time Slot"
                  value={timeSlot}
                  onChange={(e) => setTimeSlot(e.target.value)}
                  options={[
                    'Morning (8:00 AM – 11:00 AM)',
                    'Midday (11:00 AM – 2:00 PM)',
                    'Afternoon (2:00 PM – 5:00 PM)',
                    'Evening (5:00 PM – 7:30 PM)',
                  ]}
                />
              </div>

              <Textarea
                label="Additional Pickup Notes"
                rows={3}
                placeholder="Gate code, timing preference, or safety handling notes..."
                value={additionalNotes}
                onChange={(e) => setAdditionalNotes(e.target.value)}
              />

              <div style={{ display: 'flex', gap: '0.75rem', flexWrap: 'wrap', paddingTop: '0.25rem' }}>
                <Button type="submit" variant="coral" size="lg" loading={isSubmitting}>
                  <span>Submit Collection Request</span>
                  <ArrowRight size={17} />
                </Button>
                <Button type="button" variant="secondary" size="lg" onClick={handleReset}>
                  <span>Clear</span>
                </Button>
              </div>
            </form>
          </GlassPanel>

          <GlassPanel className="card-pad" style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.75rem', flexWrap: 'wrap' }}>
              <div>
                <h2 style={{ fontSize: '1.05rem', fontWeight: 700 }}>Optional Map Pin</h2>
                <p className="text-muted" style={{ fontSize: '0.84rem' }}>
                  Click on the map or use GPS so dispatchers see the exact pickup pin.
                </p>
              </div>
              <Button type="button" variant="secondary" size="sm" onClick={handleUseMyLocation}>
                <Navigation size={14} />
                <span>Use my location</span>
              </Button>
            </div>

            <div
              ref={mapContainerRef}
              style={{
                width: '100%',
                height: 310,
                borderRadius: 'var(--radius-md)',
                border: 'var(--glass-border-strong)',
                zIndex: 1,
              }}
              aria-label="Interactive pickup location map"
            />

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', fontSize: '0.82rem' }}>
              <span className="text-muted">
                {geoStatus || 'No coordinates pinned yet (optional).'}
              </span>
              {coords.lat !== null && (
                <button
                  type="button"
                  onClick={() => {
                    setCoords({ lat: null, lng: null });
                    setGeoStatus('Pin cleared.');
                  }}
                  style={{ color: 'var(--coral-600)', fontWeight: 600 }}
                >
                  Clear pin
                </button>
              )}
            </div>
          </GlassPanel>
        </div>
      </div>
    </section>
  );
}
