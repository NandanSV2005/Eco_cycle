import React, { useState } from 'react';
import { Leaf, Menu, X, ArrowRight, LogOut } from 'lucide-react';
import { Button } from './ui';

export default function Navbar({ activeTab, onNavigate, currentUser, onLogout }) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const navItems = [
    { label: 'Home', tab: 'Home' },
    { label: 'Waste Scanner', tab: 'Waste Scanner' },
    { label: 'Report Waste', tab: 'Report Waste' },
    { label: 'My Reports', tab: 'My Reports' },
    { label: 'Impact & Centers', tab: 'Impact & Centers' },
    { label: 'Learn & Recycle', tab: 'Learn & Recycle' },
  ];

  const handleNavClick = (tabName) => {
    onNavigate(tabName);
    setMobileMenuOpen(false);
  };

  return (
    <header className="navbar">
      <div className="container navbar-inner">
        <a
          href="#home"
          className="brand-logo"
          onClick={(e) => {
            e.preventDefault();
            handleNavClick('Home');
          }}
        >
          <div className="brand-logo-mark">
            <Leaf size={19} strokeWidth={2.2} />
          </div>
          <span>EcoCycle</span>
        </a>

        <nav aria-label="Citizen Navigation">
          <ul className="nav-links">
            {navItems.map((item) => (
              <li key={item.tab}>
                <button
                  type="button"
                  className={`nav-link ${activeTab === item.tab ? 'active' : ''}`}
                  onClick={() => handleNavClick(item.tab)}
                >
                  {item.label}
                </button>
              </li>
            ))}
          </ul>
        </nav>

        <div className="nav-actions">
          {currentUser && (
            <div
              className="user-chip"
              title={`${currentUser.name || 'Citizen'} (${currentUser.email || ''})`}
            >
              <span className="user-chip-dot" aria-hidden="true" />
              <span>{currentUser.name || 'Citizen'}</span>
            </div>
          )}

          <Button variant="secondary" size="sm" onClick={onLogout} aria-label="Log out">
            <LogOut size={14} />
            <span>Logout</span>
          </Button>

          <Button variant="coral" size="sm" onClick={() => handleNavClick('Waste Scanner')}>
            <span>Scan Now</span>
            <ArrowRight size={15} />
          </Button>
        </div>

        <button
          type="button"
          className="mobile-menu-toggle"
          onClick={() => setMobileMenuOpen((v) => !v)}
          aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
          aria-expanded={mobileMenuOpen}
        >
          {mobileMenuOpen ? <X size={21} /> : <Menu size={21} />}
        </button>
      </div>

      {mobileMenuOpen && (
        <div className="mobile-nav-drawer">
          {navItems.map((item) => (
            <button
              key={item.tab}
              type="button"
              className={`mobile-nav-link ${activeTab === item.tab ? 'active' : ''}`}
              onClick={() => handleNavClick(item.tab)}
            >
              {item.label}
            </button>
          ))}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              paddingTop: '0.75rem',
              marginTop: '0.4rem',
              borderTop: '1px solid rgba(15, 23, 42, 0.08)',
            }}
          >
            <span className="text-muted" style={{ fontSize: '0.85rem', fontWeight: 600 }}>
              {currentUser?.name || 'Citizen'}
            </span>
            <Button
              variant="secondary"
              size="sm"
              onClick={() => {
                setMobileMenuOpen(false);
                onLogout();
              }}
            >
              <LogOut size={14} />
              <span>Logout</span>
            </Button>
          </div>
        </div>
      )}
    </header>
  );
}
