import React from 'react';
import { Leaf, Heart, Shield } from 'lucide-react';

export default function Footer({ onNavigate, onGoAdminLogin }) {
  const handleLinkClick = (e, target) => {
    e.preventDefault();
    onNavigate(target);
  };

  return (
    <footer className="footer">
      <div className="container">
        <div className="footer-grid">
          <div className="footer-brand">
            <a
              href="#home"
              className="brand-logo"
              onClick={(e) => handleLinkClick(e, 'Home')}
            >
              <div className="brand-logo-mark" style={{ border: '1px solid rgba(255,255,255,0.16)' }}>
                <Leaf size={19} />
              </div>
              <span>EcoCycle</span>
            </a>
            <p className="footer-description">
              Verity-powered smart waste identification, India BBMP segregation guidance, and real-time municipal pickup tracking.
            </p>
          </div>

          <div>
            <h4 className="footer-column-title">Citizen Tools</h4>
            <ul className="footer-links">
              <li>
                <a href="#home" className="footer-link" onClick={(e) => handleLinkClick(e, 'Home')}>
                  Home
                </a>
              </li>
              <li>
                <a href="#scanner" className="footer-link" onClick={(e) => handleLinkClick(e, 'Waste Scanner')}>
                  Waste Scanner & Search
                </a>
              </li>
              <li>
                <a href="#report" className="footer-link" onClick={(e) => handleLinkClick(e, 'Report Waste')}>
                  Request Collection
                </a>
              </li>
              <li>
                <a href="#my-reports" className="footer-link" onClick={(e) => handleLinkClick(e, 'My Reports')}>
                  My Reports
                </a>
              </li>
              <li>
                <a href="#impact-centers" className="footer-link" onClick={(e) => handleLinkClick(e, 'Impact & Centers')}>
                  Impact & Recycling Centers
                </a>
              </li>
            </ul>
          </div>

          <div>
            <h4 className="footer-column-title">Knowledge & Access</h4>
            <ul className="footer-links">
              <li>
                <a href="#learn" className="footer-link" onClick={(e) => handleLinkClick(e, 'Learn & Recycle')}>
                  BBMP Segregation Guide
                </a>
              </li>
              <li>
                <a
                  href="#admin-login"
                  className="footer-link"
                  style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}
                  onClick={(e) => {
                    e.preventDefault();
                    onGoAdminLogin?.();
                  }}
                >
                  <Shield size={14} />
                  <span>Admin Portal Sign In</span>
                </a>
              </li>
            </ul>
          </div>
        </div>

        <div className="footer-bottom">
          <div>&copy; {new Date().getFullYear()} EcoCycle Sustainability Platform. All rights reserved.</div>
          <div className="sustainability-note">
            <Heart size={15} style={{ fill: 'var(--coral-500)', stroke: 'var(--coral-500)' }} />
            <span>Built for cleaner, safer Indian neighborhoods.</span>
          </div>
        </div>
      </div>
    </footer>
  );
}
