/**
 * Centralized API Client & Service Layer for EcoCycle
 * Connects React frontend with FastAPI backend.
 */

export const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

const TOKEN_KEY = 'ecocycle_token';
const USER_KEY = 'ecocycle_user';
const ROLE_KEY = 'ecocycle_user_role';

export const authStorage = {
  getToken: () => {
    try {
      return localStorage.getItem(TOKEN_KEY);
    } catch {
      return null;
    }
  },
  setToken: (token) => {
    try {
      localStorage.setItem(TOKEN_KEY, token);
    } catch (e) {
      console.warn('Could not save token:', e);
    }
  },
  getUser: () => {
    try {
      const data = localStorage.getItem(USER_KEY);
      return data ? JSON.parse(data) : null;
    } catch {
      return null;
    }
  },
  setUser: (user) => {
    try {
      localStorage.setItem(USER_KEY, JSON.stringify(user));
      if (user?.role) {
        localStorage.setItem(ROLE_KEY, user.role);
      }
    } catch (e) {
      console.warn('Could not save user:', e);
    }
  },
  getRole: () => {
    try {
      return localStorage.getItem(ROLE_KEY);
    } catch {
      return null;
    }
  },
  clear: () => {
    try {
      localStorage.removeItem(TOKEN_KEY);
      localStorage.removeItem(USER_KEY);
      localStorage.removeItem(ROLE_KEY);
    } catch (e) {
      console.warn('Could not clear auth storage:', e);
    }
  },
};

function buildQuery(params = {}) {
  const query = new URLSearchParams();
  Object.entries(params).forEach(([key, value]) => {
    if (
      value !== undefined &&
      value !== null &&
      value !== '' &&
      String(value).toLowerCase() !== 'all'
    ) {
      query.append(key, String(value));
    }
  });
  const str = query.toString();
  return str ? `?${str}` : '';
}

/**
 * Generic API request handler with automatic auth header injection.
 */
async function request(endpoint, options = {}) {
  const url = `${API_BASE_URL}${endpoint}`;
  const headers = { ...options.headers };

  const token = authStorage.getToken();
  if (token) {
    headers['Authorization'] = `Bearer ${token}`;
  }

  if (options.body && !(options.body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
  }

  try {
    const response = await fetch(url, { ...options, headers });

    if (response.status === 401 && !endpoint.includes('/login') && !endpoint.includes('/register')) {
      authStorage.clear();
      window.dispatchEvent(new CustomEvent('ecocycle_unauthorized'));
    }

    const contentType = response.headers.get('content-type') || '';
    const isJson = contentType.includes('application/json');
    const data = isJson ? await response.json() : await response.text();

    if (!response.ok) {
      const detail =
        (isJson && typeof data?.detail === 'string' && data.detail) ||
        (isJson && Array.isArray(data?.detail) && data.detail.map((d) => d.msg).join(', ')) ||
        (isJson && data?.message) ||
        `Request failed with status ${response.status}`;
      const error = new Error(detail);
      error.status = response.status;
      error.data = data;
      throw error;
    }

    return data;
  } catch (error) {
    if (error.name === 'TypeError' && error.message.includes('fetch')) {
      error.message = 'Unable to connect to the server. Please ensure the backend is running.';
    }
    throw error;
  }
}

/**
 * Authenticated file download helper (CSV / JSON exports).
 */
async function downloadWithAuth(endpoint, fallbackFilename) {
  const url = `${API_BASE_URL}${endpoint}`;
  const token = authStorage.getToken();
  const headers = token ? { Authorization: `Bearer ${token}` } : {};

  const response = await fetch(url, { method: 'GET', headers });
  if (response.status === 401) {
    authStorage.clear();
    window.dispatchEvent(new CustomEvent('ecocycle_unauthorized'));
  }
  if (!response.ok) {
    let message = `Export failed with status ${response.status}`;
    try {
      const errData = await response.json();
      if (errData?.detail) message = errData.detail;
    } catch {
      // ignore non-json
    }
    throw new Error(message);
  }

  const blob = await response.blob();
  const disposition = response.headers.get('content-disposition') || '';
  const match = disposition.match(/filename="?([^";\n]+)"?/i);
  const filename = match?.[1] || fallbackFilename;

  const objectUrl = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = objectUrl;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(objectUrl);
  return filename;
}

/**
 * Resolve relative image paths (/uploads/...) to full backend URLs.
 */
export function getImageUrl(imagePath) {
  if (!imagePath) return '';
  if (imagePath.startsWith('http://') || imagePath.startsWith('https://') || imagePath.startsWith('data:')) {
    return imagePath;
  }
  if (imagePath.startsWith('/uploads')) {
    return `${API_BASE_URL}${imagePath}`;
  }
  return imagePath;
}

// ----------------------------------------------------------------------
// 1. Authentication & Health APIs
// ----------------------------------------------------------------------
export const authApi = {
  register: async ({ name, email, password }) => {
    return await request('/api/auth/register', {
      method: 'POST',
      body: JSON.stringify({ name, email, password }),
    });
  },

  login: async ({ email, password }) => {
    const data = await request('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    });
    if (data?.access_token) {
      authStorage.setToken(data.access_token);
      if (data.user) {
        authStorage.setUser(data.user);
      }
    }
    return data;
  },

  getMe: async () => {
    return await request('/api/auth/me', { method: 'GET' });
  },

  changePassword: async ({ current_password, new_password }) => {
    return await request('/api/auth/change-password', {
      method: 'POST',
      body: JSON.stringify({ current_password, new_password }),
    });
  },
};

export const healthApi = {
  getStatus: async () => {
    return await request('/api/health', { method: 'GET' });
  },
};

// ----------------------------------------------------------------------
// 2. Waste Identification, Search, Taxonomy & Feedback APIs
// ----------------------------------------------------------------------
export const wasteApi = {
  identify: async (file) => {
    const formData = new FormData();
    formData.append('file', file);
    return await request('/api/waste/identify', {
      method: 'POST',
      body: formData,
    });
  },

  getReports: async (params = {}) => {
    const qs = buildQuery({ page: params.page, limit: params.limit });
    return await request(`/api/waste/reports${qs}`, { method: 'GET' });
  },

  getReportById: async (id) => {
    return await request(`/api/waste/reports/${id}`, { method: 'GET' });
  },

  deleteReport: async (id) => {
    return await request(`/api/waste/reports/${id}`, { method: 'DELETE' });
  },

  search: async (q, limit = 15) => {
    const qs = buildQuery({ q, limit });
    return await request(`/api/waste/search${qs}`, { method: 'GET' });
  },

  getTaxonomy: async () => {
    return await request('/api/waste/taxonomy', { method: 'GET' });
  },

  submitFeedback: async (reportId, payload) => {
    return await request(`/api/waste/reports/${reportId}/feedback`, {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },
};

// ----------------------------------------------------------------------
// 3. Citizen Collection Requests APIs
// ----------------------------------------------------------------------
export const collectionApi = {
  create: async ({
    waste_report_id,
    waste_type,
    quantity,
    location,
    additional_notes,
    lat,
    lng,
  }) => {
    const payload = {
      waste_report_id,
      waste_type,
      quantity,
      location,
      additional_notes,
    };
    if (typeof lat === 'number' && !Number.isNaN(lat)) payload.lat = lat;
    if (typeof lng === 'number' && !Number.isNaN(lng)) payload.lng = lng;

    return await request('/api/collection-requests', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  getAll: async (params = {}) => {
    const qs = buildQuery({ page: params.page, limit: params.limit });
    return await request(`/api/collection-requests${qs}`, { method: 'GET' });
  },

  getById: async (id) => {
    return await request(`/api/collection-requests/${id}`, { method: 'GET' });
  },

  cancel: async (id) => {
    return await request(`/api/collection-requests/${id}`, { method: 'DELETE' });
  },
};

// ----------------------------------------------------------------------
// 4. Administrator Operations, Analytics & Governance APIs
// ----------------------------------------------------------------------
export const adminApi = {
  getOverview: async () => {
    return await request('/api/admin/overview', { method: 'GET' });
  },

  getStatusFunnel: async () => {
    return await request('/api/admin/analytics/status-funnel', { method: 'GET' });
  },

  getTrend: async (period = '30d') => {
    return await request(`/api/admin/analytics/trend${buildQuery({ period })}`, { method: 'GET' });
  },

  getWasteByCategory: async () => {
    return await request('/api/admin/analytics/waste-by-category', { method: 'GET' });
  },

  getTopLocations: async (limit = 10) => {
    return await request(`/api/admin/analytics/top-locations${buildQuery({ limit })}`, { method: 'GET' });
  },

  getCollectionRequests: async (options = {}) => {
    const normalized =
      typeof options === 'string'
        ? { status: options }
        : {
            status:
              options?.status && String(options.status).toLowerCase() !== 'all'
                ? String(options.status).toLowerCase()
                : undefined,
            waste_type:
              options?.waste_type && String(options.waste_type).toLowerCase() !== 'all'
                ? options.waste_type
                : undefined,
            from_date: options?.from_date,
            to_date: options?.to_date,
            search: options?.search,
            page: options?.page,
            limit: options?.limit,
            sort_by: options?.sort_by,
            sort_order: options?.sort_order,
          };
    const qs = buildQuery(normalized);
    return await request(`/api/admin/collection-requests${qs}`, { method: 'GET' });
  },

  getCollectionRequestById: async (id) => {
    return await request(`/api/admin/collection-requests/${id}`, { method: 'GET' });
  },

  getCollectionStats: async () => {
    return await request('/api/admin/collection-requests/stats', { method: 'GET' });
  },

  acceptRequest: async (id) => {
    return await request(`/api/admin/collection-requests/${id}/accept`, { method: 'PATCH' });
  },

  rejectRequest: async (id, reason = '') => {
    return await request(`/api/admin/collection-requests/${id}/reject`, {
      method: 'PATCH',
      body: JSON.stringify({ reason }),
    });
  },

  scheduleRequest: async (id, scheduledDate) => {
    return await request(`/api/admin/collection-requests/${id}/schedule`, {
      method: 'PATCH',
      body: JSON.stringify({ scheduled_date: scheduledDate }),
    });
  },

  collectRequest: async (id) => {
    return await request(`/api/admin/collection-requests/${id}/collect`, { method: 'PATCH' });
  },

  completeRequest: async (id) => {
    return await request(`/api/admin/collection-requests/${id}/complete`, { method: 'PATCH' });
  },

  exportRequestsCsv: async (options = {}) => {
    const qs = buildQuery({
      status: options?.status ? String(options.status).toLowerCase() : undefined,
      waste_type: options?.waste_type,
      from_date: options?.from_date,
      to_date: options?.to_date,
      search: options?.search,
    });
    return await downloadWithAuth(
      `/api/admin/collection-requests/export.csv${qs}`,
      'ecocycle-collection-requests.csv'
    );
  },

  getWasteReports: async (params = {}) => {
    const qs = buildQuery({
      page: params.page,
      limit: params.limit,
      waste_type: params.waste_type,
      search: params.search,
      low_confidence: params.low_confidence !== undefined ? params.low_confidence : undefined,
    });
    return await request(`/api/admin/waste-reports${qs}`, { method: 'GET' });
  },

  deleteWasteReport: async (reportId) => {
    return await request(`/api/admin/waste-reports/${reportId}`, { method: 'DELETE' });
  },

  getUsers: async (params = {}) => {
    const qs = buildQuery({
      page: params.page,
      limit: params.limit,
      search: params.search,
      role: params.role,
      is_active: params.is_active !== '' && params.is_active !== undefined ? params.is_active : undefined,
    });
    return await request(`/api/admin/users${qs}`, { method: 'GET' });
  },

  updateUserRole: async (userId, role) => {
    return await request(`/api/admin/users/${userId}/role`, {
      method: 'PATCH',
      body: JSON.stringify({ role }),
    });
  },

  toggleUserActive: async (userId, isActive) => {
    return await request(`/api/admin/users/${userId}/deactivate`, {
      method: 'PATCH',
      body: JSON.stringify({ is_active: isActive }),
    });
  },

  getFeedback: async (params = {}) => {
    const qs = buildQuery({
      page: params.page,
      limit: params.limit,
      review_status: params.review_status,
    });
    return await request(`/api/admin/feedback${qs}`, { method: 'GET' });
  },

  reviewFeedback: async (feedbackId, payload) => {
    return await request(`/api/admin/feedback/${feedbackId}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    });
  },

  exportFeedback: async () => {
    return await request('/api/admin/feedback/export', { method: 'GET' });
  },

  getAuditLog: async (params = {}) => {
    const qs = buildQuery({
      page: params.page,
      limit: params.limit,
      action: params.action,
      admin_id: params.admin_id,
    });
    return await request(`/api/admin/audit-log${qs}`, { method: 'GET' });
  },
};
