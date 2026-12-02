// Page content and navigation work without JavaScript.
document.querySelectorAll('.copy-button').forEach(button => {
  button.addEventListener('click', async () => {
    const text = document.querySelector('#bibtex').textContent;
    try {
      if (navigator.clipboard && window.isSecureContext) await navigator.clipboard.writeText(text);
      else {
        const field = document.createElement('textarea');
        field.value = text; field.style.position = 'fixed'; field.style.opacity = '0';
        document.body.appendChild(field); field.select();
        const copied = document.execCommand('copy'); field.remove();
        if (!copied) throw new Error('Clipboard unavailable');
      }
      button.textContent = 'Copied ✓';
      setTimeout(() => { button.textContent = 'Copy citation'; }, 2000);
    } catch (_) { button.textContent = 'Select text to copy'; }
  });
});
// Keep audio/video playback under the visitor’s control and pause competing clips.
document.querySelectorAll('video').forEach(video => video.addEventListener('play', () => {
  document.querySelectorAll('video').forEach(other => { if (other !== video) other.pause(); });
}));
