import React, { useState, useRef, useEffect } from 'react';
import {
  UploadCloud,
  Camera,
  Sparkles,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  AlertCircle,
  Search,
  RefreshCw,
  Trash2,
  ArrowRight,
  Leaf,
  Flag,
  Info,
  ShieldAlert,
} from 'lucide-react';
import { wasteApi, getImageUrl } from '../services/api';
import { getBbmpTone, normalizeGuidance } from '../utils/formatters';
import {
  Badge,
  Button,
  Card,
  ConfidenceMeter,
  EmptyState,
  GlassPanel,
  Input,
  Mascot,
  Modal,
  Select,
  Skeleton,
  Textarea,
} from './ui';

function extractGuidanceFields(res) {
  const guidance = normalizeGuidance(res?.guidance || res?.recommendation) || {};
  const kbMatch = res?.kb_match && typeof res.kb_match === 'object' ? res.kb_match : null;

  const wasteType = res?.waste_type || kbMatch?.waste_type || 'Other';
  const fineClass = res?.fine_class || res?.subtype || guidance?.subtype || kbMatch?.item || null;
  const category = guidance?.category || res?.category || kbMatch?.category || wasteType;
  const indiaBin =
    res?.india_bin ||
    kbMatch?.india_bin ||
    guidance?.india_bin ||
    res?.recommended_bin ||
    guidance?.recommended_bin ||
    guidance?.bin ||
    'Verification Required';

  const disposalMethod =
    guidance?.disposal_method ||
    guidance?.recommendation ||
    guidance?.primary_method ||
    kbMatch?.disposal_method ||
    `Follow local BBMP sorting guidelines for ${wasteType}.`;

  const dos =
    kbMatch?.do_steps?.length
      ? kbMatch.do_steps
      : guidance?.do ||
        guidance?.action_steps ||
        kbMatch?.do ||
        ['Segregate cleanly at source before disposal.'];

  const donts =
    kbMatch?.dont_steps?.length
      ? kbMatch.dont_steps
      : guidance?.dont ||
        guidance?.precautions ||
        kbMatch?.dont ||
        [];

  const recyclingMethods =
    guidance?.recycling_methods || kbMatch?.recycling_methods || [];

  const environmentalImpact =
    kbMatch?.environmental_impact ||
    guidance?.environmental_impact ||
    `Properly routing ${String(wasteType).toLowerCase()} waste prevents landfill contamination and improves recovery rates.`;

  const indiaNotes =
    kbMatch?.india_notes ||
    kbMatch?.local_notes ||
    kbMatch?.notes ||
    guidance?.india_notes ||
    null;

  const top3Raw = res?.top_3_predictions || res?.top3 || res?.top_predictions || res?.predictions || [];
  const top3 = Array.isArray(top3Raw) ? top3Raw.slice(0, 3) : [];

  const hazardWarning = res?.hazard_warning || null;

  return {
    id: res?.id,
    wasteType,
    fineClass,
    category,
    indiaBin,
    confidence: typeof res?.confidence === 'number' ? res.confidence : null,
    provider: res?.provider || (typeof res?.confidence === 'number' ? 'clip' : 'gemini'),
    decisionStatus: res?.decision_status || (res?.is_low_confidence ? 'confirm_required' : 'verified'),
    confidenceLabel: res?.confidence_label || null,
    objectName: res?.object_name || fineClass || wasteType,
    material: res?.material || null,
    visibleCondition: res?.visible_condition || null,
    multipleObjects: Boolean(res?.multiple_objects),
    detectedObjects: Array.isArray(res?.detected_objects) ? res.detected_objects : [],
    reasoning: res?.reasoning || null,
    isLowConfidence: Boolean(res?.is_low_confidence),
    message: res?.message || null,
    modelUsed: res?.model_used || null,
    imagePath: res?.image_path || null,
    disposalMethod,
    dos: Array.isArray(dos) ? dos : [],
    donts: Array.isArray(donts) ? donts : [],
    recyclingMethods: Array.isArray(recyclingMethods) ? recyclingMethods : [],
    environmentalImpact,
    indiaNotes,
    kbMatch,
    top3,
    hazardWarning,
    guidance,
  };
}

function normalizeTaxonomyOptions(raw) {
  if (!raw) return [];
  if (Array.isArray(raw)) {
    return raw.map((item) =>
      typeof item === 'string'
        ? { label: item, value: item, wasteType: item }
        : {
            label: item.display_name || item.fine_class || item.name || item.label || item.id,
            value: item.fine_class || item.class_name || item.id || item.name,
            wasteType: item.waste_type || item.category || item.coarse_category || 'Other',
          }
    );
  }
  if (Array.isArray(raw.classes)) {
    return normalizeTaxonomyOptions(raw.classes);
  }
  if (Array.isArray(raw.items)) {
    return normalizeTaxonomyOptions(raw.items);
  }
  if (raw.taxonomy && typeof raw.taxonomy === 'object') {
    const out = [];
    Object.entries(raw.taxonomy).forEach(([cat, children]) => {
      if (Array.isArray(children)) {
        children.forEach((child) => {
          const val = typeof child === 'string' ? child : child.fine_class || child.name;
          out.push({ label: `${val} (${cat})`, value: val, wasteType: cat });
        });
      }
    });
    return out;
  }
  return [];
}

export default function WasteScanner({ onNavigateToReport }) {
  // Photo scan state
  const [selectedFile, setSelectedFile] = useState(null);
  const [selectedImage, setSelectedImage] = useState(null);
  const [imageName, setImageName] = useState('');
  const [dragActive, setDragActive] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [scanResult, setScanResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState('');
  const fileInputRef = useRef(null);
  const cameraInputRef = useRef(null);
  const videoRef = useRef(null);
  const cameraStreamRef = useRef(null);

  // Live camera capture modal state
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraError, setCameraError] = useState('');

  // Text item search state
  const [searchQuery, setSearchQuery] = useState('');
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState('');
  const [searchResults, setSearchResults] = useState([]);
  const [hasSearched, setHasSearched] = useState(false);
  const [selectedSearchItem, setSelectedSearchItem] = useState(null);

  // Correction / Feedback modal state
  const [feedbackOpen, setFeedbackOpen] = useState(false);
  const [taxonomyOptions, setTaxonomyOptions] = useState([]);
  const [taxonomyLoading, setTaxonomyLoading] = useState(false);
  const [correctedClass, setCorrectedClass] = useState('');
  const [feedbackNotes, setFeedbackNotes] = useState('');
  const [feedbackSubmitting, setFeedbackSubmitting] = useState(false);
  const [feedbackNotice, setFeedbackNotice] = useState(null);

  const stopCameraStream = () => {
    if (cameraStreamRef.current) {
      cameraStreamRef.current.getTracks().forEach((t) => t.stop());
      cameraStreamRef.current = null;
    }
  };

  const closeCameraModal = () => {
    stopCameraStream();
    setCameraOpen(false);
    setCameraError('');
  };

  const openCameraModal = async () => {
    setErrorMessage('');
    setCameraError('');
    if (!navigator.mediaDevices?.getUserMedia) {
      cameraInputRef.current?.click();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' } },
        audio: false,
      });
      cameraStreamRef.current = stream;
      setCameraOpen(true);
    } catch (err) {
      console.warn('Camera getUserMedia unavailable:', err);
      setCameraError(
        'Camera permission denied or no webcam found. You can still upload a photo below.'
      );
      cameraInputRef.current?.click();
    }
  };

  useEffect(() => {
    if (cameraOpen && videoRef.current && cameraStreamRef.current) {
      videoRef.current.srcObject = cameraStreamRef.current;
    }
  }, [cameraOpen]);

  useEffect(() => {
    return () => stopCameraStream();
  }, []);

  const handleCapturePhoto = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) {
      setCameraError('Camera stream is still initializing. Please wait a moment.');
      return;
    }
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          setCameraError('Could not capture frame from camera.');
          return;
        }
        const file = new File([blob], `camera_capture_${Date.now()}.jpg`, {
          type: 'image/jpeg',
        });
        closeCameraModal();
        handleFileSelect(file);
      },
      'image/jpeg',
      0.92
    );
  };

  const handleFileSelect = (file) => {
    if (!file) return;
    if (file.type.startsWith('image/') || /\.(jpg|jpeg|png|webp)$/i.test(file.name)) {
      setSelectedFile(file);
      setSelectedImage(URL.createObjectURL(file));
      setImageName(file.name);
      setScanResult(null);
      setErrorMessage('');
      setFeedbackNotice(null);
    } else {
      setErrorMessage('Unsupported file format. Please upload JPG, PNG, or WEBP.');
    }
  };

  const handleSampleSelect = async (samplePath, name) => {
    try {
      setSelectedImage(samplePath);
      setImageName(name);
      setScanResult(null);
      setErrorMessage('');
      setFeedbackNotice(null);
      const res = await fetch(samplePath);
      const blob = await res.blob();
      const file = new File([blob], name, { type: blob.type || 'image/jpeg' });
      setSelectedFile(file);
    } catch {
      setSelectedFile(null);
      setErrorMessage('Failed to load sample image.');
    }
  };

  const handleAnalyze = async () => {
    if (!selectedFile && !selectedImage) {
      setErrorMessage('Please choose or capture a waste image first.');
      return;
    }
    setErrorMessage('');
    setIsAnalyzing(true);
    setFeedbackNotice(null);

    try {
      let fileToUpload = selectedFile;
      if (!fileToUpload && selectedImage) {
        const res = await fetch(selectedImage);
        const blob = await res.blob();
        fileToUpload = new File([blob], imageName || 'waste-item.jpg', {
          type: blob.type || 'image/jpeg',
        });
      }
      const res = await wasteApi.identify(fileToUpload);
      setScanResult(extractGuidanceFields(res));
    } catch (err) {
      setErrorMessage(err.message || 'Waste classification failed. Please try again.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setSelectedImage(null);
    setImageName('');
    setScanResult(null);
    setErrorMessage('');
    setFeedbackNotice(null);
  };

  const handleItemSearch = async (e) => {
    e.preventDefault();
    const q = searchQuery.trim();
    if (!q) return;

    setSearchLoading(true);
    setSearchError('');
    setHasSearched(true);
    setSelectedSearchItem(null);

    try {
      const res = await wasteApi.search(q, 24);
      const items = Array.isArray(res) ? res : res?.results || res?.items || [];
      setSearchResults(items);
      if (items.length > 0) {
        setSelectedSearchItem(items[0]);
      }
    } catch (err) {
      setSearchError(err.message || 'Search endpoint unavailable right now.');
      setSearchResults([]);
    } finally {
      setSearchLoading(false);
    }
  };

  const openCorrectionModal = async (preselectedClass = '') => {
    setFeedbackOpen(true);
    setCorrectedClass(preselectedClass);
    setFeedbackNotes('');
    if (taxonomyOptions.length === 0) {
      setTaxonomyLoading(true);
      try {
        const tax = await wasteApi.getTaxonomy();
        const opts = normalizeTaxonomyOptions(tax);
        setTaxonomyOptions(opts);
        if (!preselectedClass && opts.length > 0) {
          setCorrectedClass(opts[0].value);
        }
      } catch {
        setTaxonomyOptions([
          { label: 'Plastic', value: 'Plastic', wasteType: 'Plastic' },
          { label: 'Paper', value: 'Paper', wasteType: 'Paper' },
          { label: 'Glass', value: 'Glass', wasteType: 'Glass' },
          { label: 'Metal', value: 'Metal', wasteType: 'Metal' },
          { label: 'Organic', value: 'Organic', wasteType: 'Organic' },
          { label: 'E-Waste', value: 'E-Waste', wasteType: 'E-Waste' },
          { label: 'Hazardous', value: 'Hazardous', wasteType: 'Hazardous' },
        ]);
      } finally {
        setTaxonomyLoading(false);
      }
    }
  };

  const handleConfirmAlternative = async (altLabel) => {
    if (!scanResult?.id) return;
    setFeedbackSubmitting(true);
    try {
      await wasteApi.submitFeedback(scanResult.id, {
        corrected_fine_class: altLabel,
        notes: 'Confirmed from candidate selection.',
      });
      setFeedbackNotice({
        type: 'success',
        text: `Thank you! Confirmed item as "${altLabel}" for model improvement.`,
      });
    } catch (err) {
      setFeedbackNotice({
        type: 'error',
        text: err.message || 'Could not record confirmation.',
      });
    } finally {
      setFeedbackSubmitting(false);
    }
  };

  const handleSubmitFeedback = async (e) => {
    e.preventDefault();
    if (!scanResult?.id || !correctedClass) return;
    setFeedbackSubmitting(true);
    try {
      await wasteApi.submitFeedback(scanResult.id, {
        corrected_fine_class: correctedClass,
        notes: feedbackNotes.trim() || undefined,
      });
      setFeedbackNotice({
        type: 'success',
        text: `Correction submitted ("${correctedClass}"). An administrator will review it.`,
      });
      setFeedbackOpen(false);
    } catch (err) {
      setFeedbackNotice({
        type: 'error',
        text: err.message || 'Failed to submit correction.',
      });
    } finally {
      setFeedbackSubmitting(false);
    }
  };

  // Clear object URLs on unmount
  useEffect(() => {
    return () => {
      if (selectedImage && selectedImage.startsWith('blob:')) {
        URL.revokeObjectURL(selectedImage);
      }
    };
  }, [selectedImage]);

  const handleForwardToReport = () => {
    if (!onNavigateToReport || !scanResult) return;
    const summaryPart = scanResult.confidence != null
      ? `${scanResult.objectName || scanResult.fineClass || scanResult.wasteType} (${Math.round(scanResult.confidence * 100)}%)`
      : `${scanResult.objectName || scanResult.fineClass || scanResult.wasteType}`;
    onNavigateToReport({
      wasteReportId: scanResult.id,
      photo: getImageUrl(scanResult.imagePath) || selectedImage,
      photoName: imageName || 'scanned-waste.jpg',
      wasteType: scanResult.wasteType,
      guidance: scanResult.guidance,
      description: `AI Scan #${scanResult.id}: ${summaryPart}. Stream: ${scanResult.indiaBin}.`,
    });
  };

  return (
    <section className="page-section">
      <div className="container">
        <div className="page-header-row">
          <div>
            <Badge tone="coral" dot={false} style={{ marginBottom: '0.65rem' }}>
              <Sparkles size={14} />
              <span>AI Classification & Disposal Search</span>
            </Badge>
            <h1 className="page-title">Waste Scanner</h1>
            <p className="subheading" style={{ marginTop: '0.35rem', maxWidth: 620 }}>
              Upload a photo, snap with your camera, or search any item by name for instant India BBMP disposal guidance.
            </p>
          </div>
          {scanResult && (
            <Button variant="secondary" onClick={handleReset}>
              <RefreshCw size={15} />
              <span>Scan Another Item</span>
            </Button>
          )}
        </div>

        {/* Item Search Bar (No photo required) */}
        <GlassPanel style={{ marginBottom: '1.75rem' }}>
          <form
            onSubmit={handleItemSearch}
            style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem', alignItems: 'flex-end' }}
          >
            <div style={{ flex: 1, minWidth: 240 }}>
              <Input
                label="Type an item name (no photo needed)"
                icon={Search}
                placeholder="e.g., blister pack, coconut shell, lithium battery, milk packet..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
            </div>
            <Button type="submit" variant="primary" loading={searchLoading}>
              <Search size={16} />
              <span>Look Up Disposal</span>
            </Button>
          </form>

          {searchError && (
            <div className="ui-alert ui-alert-error" style={{ marginTop: '1rem' }}>
              <AlertCircle size={18} style={{ flexShrink: 0 }} />
              <span>{searchError}</span>
            </div>
          )}

          {searchLoading && (
            <div style={{ marginTop: '1rem', display: 'grid', gap: '0.5rem' }}>
              <Skeleton height={22} width="45%" />
              <Skeleton height={16} width="75%" />
            </div>
          )}

          {!searchLoading && hasSearched && !searchError && searchResults.length === 0 && (
            <div style={{ marginTop: '1rem' }}>
              <EmptyState
                icon={Search}
                title={`No matching item for "${searchQuery}"`}
                description="Try a simpler keyword like 'battery', 'bottle', 'carton', or upload a photo below."
              />
            </div>
          )}

          {!searchLoading && searchResults.length > 0 && (
            <div style={{ marginTop: '1.25rem', display: 'grid', gap: '1rem' }}>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem' }}>
                {searchResults.map((item, idx) => {
                  const title = item.item_name || item.item || item.name || item.fine_class || `Result ${idx + 1}`;
                  const catLabel = item.waste_type || item.category || '';
                  const isSelected = selectedSearchItem === item;
                  return (
                    <button
                      key={`${title}-${idx}`}
                      type="button"
                      onClick={() => setSelectedSearchItem(item)}
                      className={`ui-btn ui-btn-sm ${isSelected ? 'ui-btn-primary' : 'ui-btn-secondary'}`}
                    >
                      <span>{title}</span>
                      {catLabel && (
                        <span style={{ opacity: 0.78, fontSize: '0.78em', marginLeft: 4 }}>
                          ({catLabel})
                        </span>
                      )}
                    </button>
                  );
                })}
              </div>

              {selectedSearchItem && (
                <Card style={{ background: 'var(--cream-50)' }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: '0.75rem', marginBottom: '0.75rem' }}>
                    <div>
                      <h3 style={{ fontSize: '1.1rem', fontWeight: 700 }}>
                        {selectedSearchItem.item_name || selectedSearchItem.item || selectedSearchItem.name || selectedSearchItem.fine_class}
                      </h3>
                      <span className="text-muted" style={{ fontSize: '0.85rem' }}>
                        Category: {selectedSearchItem.waste_type || selectedSearchItem.category || 'General'}
                        {selectedSearchItem.subtype ? ` · ${selectedSearchItem.subtype}` : ''}
                      </span>
                    </div>
                    <Badge tone={getBbmpTone(selectedSearchItem.india_bin || selectedSearchItem.recommended_bin)}>
                      {selectedSearchItem.india_bin || selectedSearchItem.recommended_bin || 'BBMP Stream'}
                    </Badge>
                  </div>
                  <p style={{ fontSize: '0.92rem', color: 'var(--text-secondary)', marginBottom: '0.75rem' }}>
                    {selectedSearchItem.india_notes || selectedSearchItem.disposal_method || selectedSearchItem.guidance || selectedSearchItem.notes || 'Follow stream-specific disposal guidelines.'}
                  </p>
                  {(() => {
                    const doSteps = Array.isArray(selectedSearchItem.do_steps) ? selectedSearchItem.do_steps : (Array.isArray(selectedSearchItem.do) ? selectedSearchItem.do : []);
                    const dontSteps = Array.isArray(selectedSearchItem.dont_steps) ? selectedSearchItem.dont_steps : (Array.isArray(selectedSearchItem.dont) ? selectedSearchItem.dont : []);
                    return (
                      <>
                        {doSteps.length > 0 && (
                          <ul className="guidance-list" style={{ marginBottom: dontSteps.length > 0 ? '0.6rem' : 0 }}>
                            {doSteps.map((step, i) => (
                              <li key={`do-${i}`}>
                                <CheckCircle2 size={15} className="text-eco" style={{ flexShrink: 0, marginTop: 3 }} />
                                <span>{step}</span>
                              </li>
                            ))}
                          </ul>
                        )}
                        {dontSteps.length > 0 && (
                          <ul className="guidance-list">
                            {dontSteps.map((step, i) => (
                              <li key={`dont-${i}`}>
                                <AlertCircle size={15} style={{ color: 'var(--danger-500, #dc2626)', flexShrink: 0, marginTop: 3 }} />
                                <span>{step}</span>
                              </li>
                            ))}
                          </ul>
                        )}
                      </>
                    );
                  })()}
                </Card>
              )}
            </div>
          )}
        </GlassPanel>

        {errorMessage && (
          <div
            className="ui-alert ui-alert-error"
            style={{ marginBottom: '1.25rem', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.75rem' }}
            role="alert"
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
              <AlertCircle size={18} style={{ flexShrink: 0 }} />
              <span>{errorMessage}</span>
            </div>
            {(selectedFile || selectedImage) && !isAnalyzing && (
              <Button variant="secondary" size="sm" onClick={handleAnalyze}>
                <RefreshCw size={14} />
                <span>Retry Scan</span>
              </Button>
            )}
          </div>
        )}

        {feedbackNotice && (
          <div
            className={`ui-alert ${feedbackNotice.type === 'success' ? 'ui-alert-success' : 'ui-alert-error'}`}
            style={{ marginBottom: '1.25rem' }}
          >
            {feedbackNotice.type === 'success' ? <CheckCircle2 size={18} /> : <AlertCircle size={18} />}
            <span>{feedbackNotice.text}</span>
          </div>
        )}

        {/* Hidden file & mobile camera inputs */}
        <input
          type="file"
          ref={fileInputRef}
          style={{ display: 'none' }}
          accept="image/jpeg,image/png,image/webp"
          onChange={(e) => e.target.files?.[0] && handleFileSelect(e.target.files[0])}
        />
        <input
          type="file"
          ref={cameraInputRef}
          style={{ display: 'none' }}
          accept="image/*"
          capture="environment"
          onChange={(e) => e.target.files?.[0] && handleFileSelect(e.target.files[0])}
        />

        {/* Upload State */}
        {!selectedImage && (
          <GlassPanel>
            <div
              className={`scanner-dropzone ${dragActive ? 'drag-active' : ''}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={(e) => {
                e.preventDefault();
                setDragActive(false);
              }}
              onDrop={(e) => {
                e.preventDefault();
                setDragActive(false);
                if (e.dataTransfer.files?.[0]) handleFileSelect(e.dataTransfer.files[0]);
              }}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') fileInputRef.current?.click();
              }}
              aria-label="Upload waste image"
            >
              <div style={{ display: 'flex', justifyContent: 'center', marginBottom: '1rem' }}>
                <div className="stat-icon-box" style={{ width: 64, height: 64, borderRadius: 20 }}>
                  <UploadCloud size={30} />
                </div>
              </div>
              <h2 style={{ fontSize: '1.2rem', fontWeight: 700, marginBottom: '0.35rem' }}>
                Drop your waste photo here, or browse
              </h2>
              <p className="text-muted" style={{ fontSize: '0.88rem', marginBottom: '1.25rem' }}>
                Supports JPG, PNG, WEBP up to 5 MB
              </p>

              <div
                style={{ display: 'flex', justifyContent: 'center', flexWrap: 'wrap', gap: '0.75rem' }}
                onClick={(e) => e.stopPropagation()}
              >
                <Button variant="primary" onClick={() => fileInputRef.current?.click()}>
                  <UploadCloud size={16} />
                  <span>Browse Image</span>
                </Button>
                <Button variant="coral" onClick={openCameraModal}>
                  <Camera size={16} />
                  <span>Use Camera</span>
                </Button>
              </div>

              <div
                style={{
                  marginTop: '1.5rem',
                  paddingTop: '1.1rem',
                  borderTop: '1px solid rgba(15, 23, 42, 0.08)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  flexWrap: 'wrap',
                  gap: '0.5rem',
                }}
                onClick={(e) => e.stopPropagation()}
              >
                <span className="text-muted" style={{ fontSize: '0.82rem', fontWeight: 600 }}>
                  Try a sample photo:
                </span>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => handleSampleSelect('/sample-bottle.jpg', 'sample-bottle.jpg')}
                >
                  Plastic Bottle
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => handleSampleSelect('/sample-ewaste.jpg', 'sample-ewaste.jpg')}
                >
                  E-Waste
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  onClick={() => handleSampleSelect('/sample-report-waste.jpg', 'sample-mixed.jpg')}
                >
                  Mixed Packaging
                </Button>
              </div>
            </div>
          </GlassPanel>
        )}

        {/* Preview Pending Analysis */}
        {selectedImage && !isAnalyzing && !scanResult && (
          <Card style={{ maxWidth: 640, margin: '0 auto' }}>
            <img src={selectedImage} alt="Selected waste preview" className="scanner-preview-img" />
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: '0.75rem',
                marginTop: '1.15rem',
              }}
            >
              <span className="text-muted" style={{ fontSize: '0.88rem', fontWeight: 600 }}>
                {imageName}
              </span>
              <div style={{ display: 'flex', gap: '0.65rem' }}>
                <Button variant="secondary" onClick={handleReset}>
                  <Trash2 size={15} />
                  <span>Remove</span>
                </Button>
                <Button variant="coral" onClick={handleAnalyze}>
                  <Sparkles size={16} />
                  <span>Analyze with Eco-Bot</span>
                </Button>
              </div>
            </div>
          </Card>
        )}

        {/* Animated Analyzing State */}
        {isAnalyzing && (
          <GlassPanel style={{ maxWidth: 560, margin: '0 auto', textAlign: 'center', padding: '2.75rem 1.5rem' }}>
            <div style={{ display: 'flex', justifyContent: 'center', marginBottom: '1rem' }}>
              <Mascot state="thinking" size={92} className="animate-float" />
            </div>
            <h2 style={{ fontSize: '1.25rem', fontWeight: 700 }}>Eco-Bot is inspecting your item...</h2>
            <p className="text-muted" style={{ marginTop: '0.45rem', fontSize: '0.92rem' }}>
              Identifying object &amp; material via Gemini Vision, checking hazard safety, and matching EcoCycle BBMP rules.
            </p>
          </GlassPanel>
        )}

        {/* Result View */}
        {scanResult && (
          <div style={{ display: 'grid', gap: '1.25rem' }}>
            {/* Hazard Warning Banner — strictly gated to confident Hazardous / E-Waste */}
            {scanResult.hazardWarning?.triggered && !scanResult.isLowConfidence && (
              <div className="ui-alert ui-alert-error" role="alert">
                <ShieldAlert size={22} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>
                  <strong style={{ display: 'block', marginBottom: '0.2rem' }}>
                    Hazard Safety Alert:{' '}
                    {scanResult.hazardWarning.label && scanResult.hazardWarning.label !== 'Other'
                      ? scanResult.hazardWarning.label
                      : scanResult.hazardWarning.matched_classes?.[0] || 'Hazardous / E-Waste'}
                  </strong>
                  <span>
                    {scanResult.hazardWarning.message ||
                      'This item may contain toxic, flammable, or sharp components. Do not place in regular wet or dry bins.'}
                  </span>
                </div>
              </div>
            )}

            {/* Multiple Objects or Ambiguous Confirmation Banner */}
            {scanResult.isLowConfidence && (
              <div className="ui-alert ui-alert-warning" role="status">
                <AlertTriangle size={20} style={{ flexShrink: 0, marginTop: 2 }} />
                <div style={{ flex: 1 }}>
                  <strong style={{ display: 'block', marginBottom: '0.25rem' }}>
                    {scanResult.multipleObjects
                      ? 'Multiple Objects Detected — Select Item to Classify'
                      : 'Confirmation Required'}
                  </strong>
                  <span>
                    {scanResult.multipleObjects && scanResult.detectedObjects.length > 0
                      ? `${scanResult.message || 'Multiple objects appeared in the photo.'} Detected: ${scanResult.detectedObjects.join(', ')}.`
                      : (scanResult.message || "We're not completely sure what this item is. Please select the correct item below, search by name above, or retake a clearer close-up photo.")}
                  </span>
                  {scanResult.hazardWarning?.mild_note && !scanResult.hazardWarning?.triggered && (
                    <div
                      style={{
                        marginTop: '0.5rem',
                        fontSize: '0.84rem',
                        color: 'var(--text-secondary)',
                        fontWeight: 500,
                      }}
                    >
                      Note: {scanResult.hazardWarning.mild_note}
                    </div>
                  )}
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem', marginTop: '0.75rem' }}>
                    {(() => {
                      const seenCats = new Set();
                      const filtered = (scanResult.top3 || []).filter((pred) => {
                        const prob = Number(pred.confidence ?? 0);
                        if (prob < 0.12) return false;
                        const catKey = pred.waste_type || pred.fine_class || 'unknown';
                        if (seenCats.has(catKey)) return false;
                        seenCats.add(catKey);
                        return true;
                      });
                      if (filtered.length > 0) {
                        return filtered.map((pred, i) => {
                          const label = pred.fine_class || pred.class || pred.label || pred.waste_type || `Option ${i + 1}`;
                          const title = pred.display_name || label;
                          return (
                            <Button
                              key={`${label}-${i}`}
                              variant="secondary"
                              size="sm"
                              disabled={feedbackSubmitting}
                              onClick={() => handleConfirmAlternative(label)}
                            >
                              Confirm: {title}
                            </Button>
                          );
                        });
                      }
                      return ['Plastic', 'Paper', 'Glass', 'Metal', 'Organic', 'E-Waste', 'Hazardous'].map((cat) => (
                        <Button
                          key={cat}
                          variant="secondary"
                          size="sm"
                          disabled={feedbackSubmitting}
                          onClick={() => handleConfirmAlternative(cat)}
                        >
                          Select: {cat}
                        </Button>
                      ));
                    })()}
                    <Button variant="coral" size="sm" onClick={() => openCorrectionModal()}>
                      <Flag size={14} />
                      <span>None of these / something else</span>
                    </Button>
                    <Button variant="secondary" size="sm" onClick={handleClearImage}>
                      <RotateCcw size={14} />
                      <span>Retake / Upload Another</span>
                    </Button>
                  </div>
                </div>
              </div>
            )}

            <div className="scanner-grid">
              {/* Left Column: Image + Top-3 + Actions */}
              <div style={{ display: 'grid', gap: '1.25rem' }}>
                <Card>
                  <img
                    src={getImageUrl(scanResult.imagePath) || selectedImage}
                    alt="Scanned waste item"
                    className="scanner-preview-img"
                  />
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      marginTop: '1rem',
                      fontSize: '0.82rem',
                      color: 'var(--text-muted)',
                    }}
                  >
                    <span>Report #{scanResult.id}</span>
                    {scanResult.modelUsed && <span>Model: {scanResult.modelUsed}</span>}
                  </div>
                </Card>

                {scanResult.top3.length > 0 && (
                  <Card>
                    <h3 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '0.85rem' }}>
                      {(scanResult.provider === 'clip' || scanResult.provider === 'onnx')
                        ? 'Top-3 Calibrated Visual Matches'
                        : 'Taxonomy Match Details'}
                    </h3>
                    <div className="top3-list">
                      {scanResult.top3.map((pred, idx) => {
                        const label = pred.fine_class || pred.class || pred.label || pred.waste_type || 'Item';
                        const cat = pred.waste_type || pred.category;
                        const prob =
                          typeof pred.confidence === 'number'
                            ? Math.round((pred.confidence > 1 ? pred.confidence : pred.confidence * 100))
                            : typeof pred.probability === 'number'
                            ? Math.round((pred.probability > 1 ? pred.probability : pred.probability * 100))
                            : null;
                        return (
                          <div key={`${label}-${idx}`} className="top3-row">
                            <div>
                              <span style={{ fontWeight: 700, fontSize: '0.9rem' }}>
                                {idx + 1}. {label}
                              </span>
                              {cat && (
                                <span className="text-muted" style={{ fontSize: '0.8rem', marginLeft: '0.45rem' }}>
                                  ({cat})
                                </span>
                              )}
                            </div>
                            {prob !== null && (
                              <Badge tone={idx === 0 ? 'navy' : 'coral'} dot={false}>
                                {prob}%
                              </Badge>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </Card>
                )}
              </div>

              {/* Right Column: Classification, Bin, Guidance */}
              <div style={{ display: 'grid', gap: '1.25rem' }}>
                <GlassPanel>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.75rem', marginBottom: '1rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                      <Mascot
                        state={scanResult.hazardWarning?.triggered ? 'warning' : scanResult.isLowConfidence ? 'warning' : 'success'}
                        size={54}
                      />
                      <div>
                        <span className="text-muted" style={{ fontSize: '0.78rem', fontWeight: 700, textTransform: 'uppercase' }}>
                          {scanResult.category}
                        </span>
                        <h2 style={{ fontSize: '1.5rem', fontWeight: 800 }}>
                          {scanResult.objectName || scanResult.fineClass || scanResult.wasteType}
                        </h2>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.5rem', marginTop: '0.25rem', fontSize: '0.84rem' }} className="text-muted">
                          <span>Category: <strong>{scanResult.wasteType}</strong></span>
                          {scanResult.fineClass && (
                            <span>· Class: <code>{scanResult.fineClass}</code></span>
                          )}
                          {scanResult.material && (
                            <span>· Material: <strong>{scanResult.material}</strong></span>
                          )}
                          {scanResult.visibleCondition && (
                            <span>· Condition: {scanResult.visibleCondition}</span>
                          )}
                        </div>
                      </div>
                    </div>

                    <Badge tone={getBbmpTone(scanResult.indiaBin)}>
                      {scanResult.indiaBin}
                    </Badge>
                  </div>

                  {scanResult.confidence != null ? (
                    <ConfidenceMeter confidence={scanResult.confidence} label="Calibrated Model Confidence" />
                  ) : (
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        flexWrap: 'wrap',
                        gap: '0.5rem',
                        padding: '0.75rem 1rem',
                        borderRadius: 'var(--radius-md)',
                        background: scanResult.isLowConfidence ? 'rgba(245, 158, 11, 0.1)' : 'rgba(46, 133, 94, 0.08)',
                        border: `1px solid ${scanResult.isLowConfidence ? 'rgba(245, 158, 11, 0.28)' : 'rgba(46, 133, 94, 0.24)'}`,
                      }}
                    >
                      <span style={{ fontWeight: 700, fontSize: '0.86rem' }}>
                        {scanResult.confidenceLabel || (scanResult.isLowConfidence ? 'Confirmation Required' : 'Verified via Gemini Vision + EcoCycle Taxonomy')}
                      </span>
                      <Badge tone={scanResult.isLowConfidence ? 'amber' : 'eco'} dot={false}>
                        {scanResult.isLowConfidence ? 'Confirm Item' : 'Taxonomy Verified'}
                      </Badge>
                      {scanResult.reasoning && (
                        <p className="text-muted" style={{ flexBasis: '100%', fontSize: '0.82rem', margin: 0 }}>
                          Observation: {scanResult.reasoning}
                        </p>
                      )}
                    </div>
                  )}

                  <div
                    style={{
                      marginTop: '1.25rem',
                      padding: '1rem',
                      borderRadius: 'var(--radius-md)',
                      background: 'var(--cream-50)',
                      border: '1px solid rgba(15, 23, 42, 0.08)',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', fontWeight: 700, fontSize: '0.9rem', marginBottom: '0.35rem' }}>
                      <Info size={16} className="text-coral" />
                      <span>Disposal Method</span>
                    </div>
                    <p style={{ fontSize: '0.92rem', color: 'var(--text-secondary)' }}>
                      {scanResult.disposalMethod}
                    </p>
                  </div>

                  {scanResult.indiaNotes && (
                    <div className="ui-alert ui-alert-info" style={{ marginTop: '1rem' }}>
                      <Info size={18} style={{ flexShrink: 0, marginTop: 2 }} />
                      <div>
                        <strong style={{ display: 'block', marginBottom: '0.15rem' }}>
                          India / BBMP Notes
                        </strong>
                        <span>{scanResult.indiaNotes}</span>
                      </div>
                    </div>
                  )}
                </GlassPanel>

                <div className="guidance-columns">
                  <Card>
                    <h3 style={{ fontSize: '0.98rem', fontWeight: 700, marginBottom: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                      <CheckCircle2 size={17} className="text-eco" />
                      <span>Do This</span>
                    </h3>
                    <ul className="guidance-list">
                      {scanResult.dos.map((item, idx) => (
                        <li key={idx}>
                          <CheckCircle2 size={15} className="text-eco" style={{ flexShrink: 0, marginTop: 3 }} />
                          <span>{item}</span>
                        </li>
                      ))}
                    </ul>
                  </Card>

                  <Card>
                    <h3 style={{ fontSize: '0.98rem', fontWeight: 700, marginBottom: '0.75rem', display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                      <XCircle size={17} style={{ color: 'var(--red-500)' }} />
                      <span>Avoid This</span>
                    </h3>
                    {scanResult.donts.length > 0 ? (
                      <ul className="guidance-list">
                        {scanResult.donts.map((item, idx) => (
                          <li key={idx}>
                            <XCircle size={15} style={{ color: 'var(--red-500)', flexShrink: 0, marginTop: 3 }} />
                            <span>{item}</span>
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="text-muted" style={{ fontSize: '0.88rem' }}>
                        Keep clean, dry, and uncontaminated with wet food waste.
                      </p>
                    )}
                  </Card>
                </div>

                <Card style={{ background: 'var(--eco-100)', borderColor: 'var(--eco-200)' }}>
                  <div style={{ display: 'flex', alignItems: 'flex-start', gap: '0.75rem' }}>
                    <Leaf size={20} className="text-eco" style={{ flexShrink: 0, marginTop: 2 }} />
                    <div>
                      <div style={{ fontWeight: 700, fontSize: '0.92rem', color: 'var(--eco-700)' }}>
                        Environmental Impact
                      </div>
                      <p style={{ fontSize: '0.88rem', color: 'var(--eco-700)', marginTop: '0.2rem' }}>
                        {scanResult.environmentalImpact}
                      </p>
                    </div>
                  </div>
                </Card>

                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.75rem', justifyContent: 'space-between' }}>
                  <Button variant="secondary" onClick={() => openCorrectionModal()}>
                    <Flag size={15} />
                    <span>Is this wrong? Correct label</span>
                  </Button>
                  <Button variant="coral" onClick={handleForwardToReport}>
                    <span>Request Collection</span>
                    <ArrowRight size={16} />
                  </Button>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Correction Modal */}
      <Modal
        open={feedbackOpen}
        onClose={() => setFeedbackOpen(false)}
        title="Suggest a Label Correction"
        subtitle="Your feedback helps improve our India waste classification model."
        footer={
          <>
            <Button variant="secondary" onClick={() => setFeedbackOpen(false)}>
              Cancel
            </Button>
            <Button
              variant="coral"
              loading={feedbackSubmitting}
              onClick={handleSubmitFeedback}
              disabled={!correctedClass}
            >
              Submit Correction
            </Button>
          </>
        }
      >
        <form onSubmit={handleSubmitFeedback} style={{ display: 'grid', gap: '1rem' }}>
          {taxonomyLoading ? (
            <Skeleton height={42} />
          ) : (
            <Select
              label="Correct Waste Class"
              required
              value={correctedClass}
              onChange={(e) => setCorrectedClass(e.target.value)}
              options={taxonomyOptions}
            />
          )}
          <Textarea
            label="Optional Notes"
            placeholder="Describe the material or packaging (e.g., multi-layer snack wrapper)..."
            value={feedbackNotes}
            onChange={(e) => setFeedbackNotes(e.target.value)}
          />
        </form>
      </Modal>

      {/* Live Camera Capture Modal */}
      <Modal
        open={cameraOpen}
        onClose={closeCameraModal}
        title="Capture Waste Photo"
        description="Center the waste item in frame and click Capture Photo."
        footer={
          <>
            <Button variant="secondary" onClick={closeCameraModal}>
              Cancel
            </Button>
            <Button variant="coral" onClick={handleCapturePhoto}>
              <Camera size={16} />
              <span>Capture Photo</span>
            </Button>
          </>
        }
      >
        <div style={{ display: 'grid', gap: '0.75rem' }}>
          {cameraError && (
            <div className="ui-alert ui-alert-error" role="alert">
              <AlertCircle size={18} style={{ flexShrink: 0 }} />
              <span>{cameraError}</span>
            </div>
          )}
          <div
            style={{
              width: '100%',
              borderRadius: 'var(--radius-md)',
              overflow: 'hidden',
              background: '#0F172A',
              aspectRatio: '4 / 3',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              style={{ width: '100%', height: '100%', objectFit: 'cover' }}
            />
          </div>
        </div>
      </Modal>
    </section>
  );
}
