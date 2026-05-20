import React, { useState } from 'react';
import axios from 'axios';

function App() {
  const [sourceFace, setSourceFace] = useState(null);
  const [targetMedia, setTargetMedia] = useState(null);
  const [resultUrl, setResultUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [mediaType, setMediaType] = useState('image');

  const handleSourceFaceChange = (e) => {
    setSourceFace(e.target.files[0]);
  };

  const handleTargetMediaChange = (e) => {
    setTargetMedia(e.target.files[0]);
    if (e.target.files[0] && e.target.files[0].type.startsWith('video')) {
      setMediaType('video');
    } else {
      setMediaType('image');
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!sourceFace || !targetMedia) return;
    setLoading(true);
    setResultUrl(null);
    const formData = new FormData();
    formData.append('source_face', sourceFace);
    formData.append('target_media', targetMedia);
    try {
      const endpoint = mediaType === 'video' ? '/swap-video' : '/swap-image';
      const response = await axios.post(`http://localhost:8000${endpoint}`, formData, {
        responseType: 'blob',
      });
      const url = URL.createObjectURL(response.data);
      setResultUrl(url);
    } catch (err) {
      alert('Face swap failed.');
    }
    setLoading(false);
  };

  return (
    <div style={{ maxWidth: 500, margin: 'auto', padding: 20 }}>
      <h2>Face Swap App</h2>
      <form onSubmit={handleSubmit}>
        <div>
          <label>Upload Source Face Image:</label><br />
          <input type="file" accept="image/*" onChange={handleSourceFaceChange} required />
        </div>
        <div style={{ marginTop: 10 }}>
          <label>Upload Target Image or Video:</label><br />
          <input type="file" accept="image/*,video/*" onChange={handleTargetMediaChange} required />
        </div>
        <button type="submit" style={{ marginTop: 20 }} disabled={loading}>
          {loading ? 'Processing...' : 'Swap Face'}
        </button>
      </form>
      {resultUrl && (
        <div style={{ marginTop: 20 }}>
          <h4>Result:</h4>
          {mediaType === 'video' ? (
            <video src={resultUrl} controls width="100%" />
          ) : (
            <img src={resultUrl} alt="Result" style={{ maxWidth: '100%' }} />
          )}
          <a href={resultUrl} download style={{ display: 'block', marginTop: 10 }}>
            Download Result
          </a>
        </div>
      )}
    </div>
  );
}

export default App;
