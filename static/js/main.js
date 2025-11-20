// Interactive upload and preview script for the redesigned UI
document.addEventListener('DOMContentLoaded', function () {
  var dropzone = document.getElementById('dropzone');
  var fileInput = document.getElementById('fileInput');
  var preview = document.getElementById('preview');
  var livePreview = document.getElementById('livePreview');
  var uploadBtn = document.getElementById('uploadBtn');
  var analyzeBtnSmall = document.getElementById('analyzeBtnSmall');
  var clearBtn = document.getElementById('clearBtn');
  var progressWrapper = document.getElementById('progressWrapper');
  var uploadProgress = document.getElementById('uploadProgress');

  function setModelStatus(text, cls) {
    var el = document.getElementById('modelStatus');
    if (!el) return;
    el.textContent = text;
    el.className = cls ? ('badge ' + cls) : 'badge badge-secondary';
  }

  // Dropzone interactions
  if (dropzone) {
    dropzone.addEventListener('click', function () { if (fileInput) fileInput.click(); });
    dropzone.addEventListener('dragover', function (e) { e.preventDefault(); dropzone.classList.add('dragover'); });
    dropzone.addEventListener('dragleave', function (e) { dropzone.classList.remove('dragover'); });
    dropzone.addEventListener('drop', function (e) {
      e.preventDefault(); dropzone.classList.remove('dragover');
      var f = e.dataTransfer.files && e.dataTransfer.files[0];
      if (f && fileInput) {
        fileInput.files = e.dataTransfer.files;
        showPreview();
      }
    });
  }

  if (fileInput) fileInput.addEventListener('change', showPreview);

  function showPreview() {
    var f = fileInput && fileInput.files && fileInput.files[0];
    if (!f) return;
    var url = URL.createObjectURL(f);
    // create a small preview video element
    preview.innerHTML = '';
    var v = document.createElement('video');
    v.controls = true; v.src = url; v.className = 'w-100 rounded'; v.style.maxHeight = '220px';
    preview.appendChild(v);
    if (livePreview) livePreview.innerHTML = '';
    var lp = document.createElement('video'); lp.src = url; lp.controls = true; lp.style.maxWidth='100%'; lp.className='rounded';
    if (livePreview) livePreview.appendChild(lp);
  }

  if (clearBtn) clearBtn.addEventListener('click', function () {
    if (fileInput) fileInput.value = '';
    preview.innerHTML = ''; if (livePreview) livePreview.innerHTML = 'No video chosen';
  });

  function uploadCurrent() {
    var f = fileInput && fileInput.files && fileInput.files[0];
    if (!f) { alert('Please choose a video first'); return; }
    var form = new FormData(); form.append('video', f);
    if(progressWrapper) progressWrapper.style.display = 'block'; if(uploadBtn) uploadBtn.disabled = true;
    var xhr = new XMLHttpRequest(); xhr.open('POST', '/predict');
    xhr.upload.addEventListener('progress', function (e) {
      if (e.lengthComputable) { var pct = Math.round((e.loaded / e.total) * 100); if(uploadProgress){ uploadProgress.style.width = pct + '%'; uploadProgress.textContent = pct + '%'; } }
    });
    xhr.onload = function () { if (xhr.status >= 200 && xhr.status < 400) { document.open(); document.write(xhr.responseText); document.close(); } else { alert('Upload failed: '+xhr.statusText); if(uploadBtn) uploadBtn.disabled = false; } };
    xhr.onerror = function () { alert('Upload error'); if(uploadBtn) uploadBtn.disabled = false; };
    xhr.send(form);
  }

  if (uploadBtn) uploadBtn.addEventListener('click', uploadCurrent);
  if (analyzeBtnSmall) analyzeBtnSmall.addEventListener('click', uploadCurrent);
});
