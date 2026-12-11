import React, { useEffect, useState } from 'react';
import Navbar from './components/Navbar';
import Hero from './components/Hero';
import Stats from './components/Stats';
import HowItWorks from './components/HowItWorks';
import WasteScanner from './components/WasteScanner';
import ReportWaste from './components/ReportWaste';
import MyReports from './components/MyReports';
import ImpactAndCenters from './components/ImpactAndCenters';
import LearnRecycle from './components/LearnRecycle';
import Footer from './components/Footer';
import ToastNotice from './components/ToastNotice';
import LoginRoleSelect from './components/LoginRoleSelect';
import AdminLogin from './components/AdminLogin';
import AdminAccessGuard from './components/AdminAccessGuard';
import AdminLayout from './components/admin/AdminLayout';
import AdminOverview from './components/admin/AdminOverview';
import AdminRequests from './components/admin/AdminRequests';
import AdminReports from './components/admin/AdminReports';
import AdminMap from './components/admin/AdminMap';
import AdminAnalytics from './components/admin/AdminAnalytics';
import AdminUsers from './components/admin/AdminUsers';
import AdminFeedback from './components/admin/AdminFeedback';
import AdminAuditLog from './components/admin/AdminAuditLog';
import { adminApi, authApi, authStorage } from './services/api';

const CITIZEN_TABS = {
  Home: '#home',
  'Waste Scanner': '#scanner',
  'Report Waste': '#report',
  'My Reports': '#my-reports',
  'Impact & Centers': '#impact-centers',
  'Learn & Recycle': '#learn',
};

const HASH_TO_CITIZEN_TAB = {
  '': 'Home',
  '#': 'Home',
  '#home': 'Home',
  '#scanner': 'Waste Scanner',
  '#report': 'Report Waste',
  '#my-reports': 'My Reports',
  '#impact-centers': 'Impact & Centers',
  '#learn': 'Learn & Recycle',
};

const ADMIN_SECTION_HASHES = {
  overview: '#admin/overview',
  requests: '#admin/requests',
  reports: '#admin/reports',
  map: '#admin/map',
  analytics: '#admin/analytics',
  users: '#admin/users',
  feedback: '#admin/feedback',
  audit: '#admin/audit',
};

function parseAdminSectionFromHash(hash) {
  if (!hash) return null;
  if (hash === '#dashboard' || hash === '#admin') return 'overview';
  if (hash === '#all-reports') return 'requests';
  if (hash === '#map') return 'map';
  if (hash === '#analytics') return 'analytics';
  if (hash.startsWith('#admin/')) {
    const sub = hash.replace('#admin/', '');
    if (ADMIN_SECTION_HASHES[sub]) return sub;
  }
  return null;
}

export default function App() {
  const [currentUser, setCurrentUser] = useState(() => {
    const token = authStorage.getToken();
    return token ? authStorage.getUser() : null;
  });
  const [currentRole, setCurrentRole] = useState(() => {
    const token = authStorage.getToken();
    return token ? authStorage.getRole() : null;
  });

  const [authRoute, setAuthRoute] = useState(() =>
    typeof window !== 'undefined' && window.location.hash === '#admin-login'
      ? 'admin-login'
      : 'citizen-login'
  );

  const [activeTab, setActiveTab] = useState(() => {
    if (typeof window !== 'undefined' && window.location.hash) {
      return HASH_TO_CITIZEN_TAB[window.location.hash] || 'Home';
    }
    return 'Home';
  });

  const [adminSection, setAdminSection] = useState(() => {
    if (typeof window !== 'undefined') {
      return parseAdminSectionFromHash(window.location.hash) || 'overview';
    }
    return 'overview';
  });

  const [toastMessage, setToastMessage] = useState(null);
  const [prefilledReport, setPrefilledReport] = useState(null);
  const [submittedCount, setSubmittedCount] = useState(0);
  const [globalSearch, setGlobalSearch] = useState('');

  const showToast = (msg) => {
    setToastMessage(msg);
    setTimeout(() => {
      setToastMessage((prev) => (prev === msg ? null : prev));
    }, 4000);
  };

  // Validate stored JWT session on mount
  useEffect(() => {
    const token = authStorage.getToken();
    if (token) {
      authApi
        .getMe()
        .then((user) => {
          setCurrentUser(user);
          setCurrentRole(user.role);
          authStorage.setUser(user);
        })
        .catch(() => {
          authStorage.clear();
          setCurrentUser(null);
          setCurrentRole(null);
          showToast('Session expired. Please sign in again.');
        });
    } else {
      authStorage.clear();
      setCurrentUser(null);
      setCurrentRole(null);
    }

    const handleUnauthorized = () => {
      authStorage.clear();
      setCurrentRole(null);
      setCurrentUser(null);
      showToast('Session expired. Please sign in again.');
    };
    window.addEventListener('ecocycle_unauthorized', handleUnauthorized);
    return () => window.removeEventListener('ecocycle_unauthorized', handleUnauthorized);
  }, []);

  // Poll submitted badge count for admin shell
  useEffect(() => {
    if (currentRole !== 'admin') return;
    adminApi
      .getCollectionStats()
      .then((stats) => {
        if (typeof stats?.submitted === 'number') setSubmittedCount(stats.submitted);
      })
      .catch(() => {});
  }, [currentRole, adminSection]);

  // Listen to hash changes (#admin-login, #admin/*, citizen tabs)
  useEffect(() => {
    const syncHash = () => {
      const hash = window.location.hash;
      if (hash === '#admin-login') {
        setAuthRoute('admin-login');
        return;
      }
      if (!currentRole) {
        setAuthRoute('citizen-login');
        return;
      }
      if (currentRole === 'admin') {
        const sec = parseAdminSectionFromHash(hash) || 'overview';
        setAdminSection(sec);
      } else {
        if (parseAdminSectionFromHash(hash)) {
          setActiveTab('__admin_blocked__');
        } else {
          setActiveTab(HASH_TO_CITIZEN_TAB[hash] || 'Home');
        }
      }
    };
    window.addEventListener('hashchange', syncHash);
    window.addEventListener('popstate', syncHash);
    return () => {
      window.removeEventListener('hashchange', syncHash);
      window.removeEventListener('popstate', syncHash);
    };
  }, [currentRole]);

  const handleLoginSuccess = (user, role) => {
    setCurrentUser(user);
    setCurrentRole(role);
    if (role === 'admin') {
      setAdminSection('overview');
      window.history.replaceState(null, '', ADMIN_SECTION_HASHES.overview);
      showToast(`Welcome back, Administrator ${user?.name || ''}!`);
    } else {
      setActiveTab('Home');
      window.history.replaceState(null, '', '#home');
      showToast(`Welcome back, ${user?.name || 'Citizen'}!`);
    }
  };

  const handleLogout = () => {
    authStorage.clear();
    setCurrentRole(null);
    setCurrentUser(null);
    setAuthRoute('citizen-login');
    window.location.hash = '';
    showToast('Logged out successfully.');
  };

  const handleCitizenNavigate = (tabName) => {
    window.scrollTo({ top: 0, behavior: 'smooth' });
    let resolved = 'Home';
    if (['Scan Waste', 'Waste Scanner', 'Scan', 'Scan Your Waste', 'Get Started'].includes(tabName)) {
      resolved = 'Waste Scanner';
    } else if (['Report Waste', 'Report a Location', 'Report'].includes(tabName)) {
      resolved = 'Report Waste';
    } else if (['My Reports', 'View My Reports'].includes(tabName)) {
      resolved = 'My Reports';
    } else if (['Impact & Centers', 'Impact', 'Recycling Centers'].includes(tabName)) {
      resolved = 'Impact & Centers';
    } else if (['Learn & Recycle', 'Recycling Guide', 'Learn'].includes(tabName)) {
      resolved = 'Learn & Recycle';
    } else if (tabName === 'Support') {
      showToast('EcoCycle Support: Reach municipal dispatch at support@ecocycle.org.');
      return;
    }

    setActiveTab(resolved);
    const targetHash = CITIZEN_TABS[resolved] || '#home';
    if (window.location.hash !== targetHash) {
      window.history.pushState(null, '', targetHash);
    }
  };

  const handleAdminSelectSection = (sectionKey) => {
    setAdminSection(sectionKey);
    const targetHash = ADMIN_SECTION_HASHES[sectionKey] || ADMIN_SECTION_HASHES.overview;
    if (window.location.hash !== targetHash) {
      window.history.pushState(null, '', targetHash);
    }
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  // Unauthenticated view
  if (!currentRole) {
    return (
      <div className="app-root">
        {authRoute === 'admin-login' ? (
          <AdminLogin
            onLoginSuccess={handleLoginSuccess}
            onBackToCitizen={() => {
              setAuthRoute('citizen-login');
              window.history.replaceState(null, '', '#home');
            }}
          />
        ) : (
          <LoginRoleSelect
            onLoginSuccess={handleLoginSuccess}
            onGoAdminLogin={() => {
              setAuthRoute('admin-login');
              window.location.hash = '#admin-login';
            }}
          />
        )}
        <ToastNotice message={toastMessage} onClose={() => setToastMessage(null)} />
      </div>
    );
  }

  // Administrator Shell
  if (currentRole === 'admin') {
    return (
      <div className="app-root">
        <AdminLayout
          activeSection={adminSection}
          onSelectSection={handleAdminSelectSection}
          currentUser={currentUser}
          onLogout={handleLogout}
          submittedCount={submittedCount}
          globalSearch={globalSearch}
          onGlobalSearch={setGlobalSearch}
          onToast={showToast}
        >
          {adminSection === 'requests' ? (
            <AdminRequests
              externalSearch={globalSearch}
              onToast={showToast}
              onStatsChange={(st) => {
                if (typeof st?.submitted === 'number') setSubmittedCount(st.submitted);
              }}
            />
          ) : adminSection === 'reports' ? (
            <AdminReports onToast={showToast} />
          ) : adminSection === 'map' ? (
            <AdminMap onToast={showToast} />
          ) : adminSection === 'analytics' ? (
            <AdminAnalytics onToast={showToast} />
          ) : adminSection === 'users' ? (
            <AdminUsers currentUser={currentUser} onToast={showToast} />
          ) : adminSection === 'feedback' ? (
            <AdminFeedback onToast={showToast} />
          ) : adminSection === 'audit' ? (
            <AdminAuditLog onToast={showToast} />
          ) : (
            <AdminOverview
              onSelectSection={handleAdminSelectSection}
              onOverviewLoaded={(ov) => {
                if (typeof ov?.requests_by_status?.submitted === 'number') {
                  setSubmittedCount(ov.requests_by_status.submitted);
                }
              }}
            />
          )}
        </AdminLayout>
        <ToastNotice message={toastMessage} onClose={() => setToastMessage(null)} />
      </div>
    );
  }

  // Citizen Experience
  const isBlockedAdminRoute =
    activeTab === '__admin_blocked__' || Boolean(parseAdminSectionFromHash(window.location.hash));

  return (
    <div className="app-root">
      <Navbar
        activeTab={activeTab}
        onNavigate={handleCitizenNavigate}
        currentUser={currentUser}
        onLogout={handleLogout}
      />
      <main>
        {isBlockedAdminRoute ? (
          <AdminAccessGuard onNavigate={handleCitizenNavigate} attemptedTab="Administrator Suite" />
        ) : activeTab === 'Waste Scanner' ? (
          <WasteScanner
            onNavigateToReport={(scannerData) => {
              setPrefilledReport(scannerData);
              handleCitizenNavigate('Report Waste');
            }}
          />
        ) : activeTab === 'Report Waste' ? (
          <ReportWaste
            initialData={prefilledReport}
            onViewMyReports={(reportCode) => {
              handleCitizenNavigate('My Reports');
              showToast(`Tracking collection request ${reportCode} in My Reports.`);
            }}
          />
        ) : activeTab === 'My Reports' ? (
          <MyReports onNavigate={handleCitizenNavigate} />
        ) : activeTab === 'Impact & Centers' ? (
          <ImpactAndCenters onNavigate={handleCitizenNavigate} />
        ) : activeTab === 'Learn & Recycle' ? (
          <LearnRecycle />
        ) : (
          <>
            <Hero onAction={handleCitizenNavigate} />
            <Stats />
            <HowItWorks onAction={handleCitizenNavigate} currentRole={currentRole} />
          </>
        )}
      </main>
      <Footer
        onNavigate={handleCitizenNavigate}
        onGoAdminLogin={() => {
          authStorage.clear();
          setCurrentRole(null);
          setCurrentUser(null);
          setAuthRoute('admin-login');
          window.location.hash = '#admin-login';
        }}
      />
      <ToastNotice message={toastMessage} onClose={() => setToastMessage(null)} />
    </div>
  );
}
