// ====== 粒子背景系统 ======
const canvas = document.getElementById('particleCanvas');
const ctx = canvas.getContext('2d');
let particles = [];
let mouseX = 0, mouseY = 0;

function resizeCanvas() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
}
resizeCanvas();
window.addEventListener('resize', resizeCanvas);

document.addEventListener('mousemove', function(e) {
    mouseX = e.clientX;
    mouseY = e.clientY;
});

class Particle {
    constructor() {
        this.reset();
    }
    reset() {
        this.x = Math.random() * canvas.width;
        this.y = Math.random() * canvas.height;
        this.size = Math.random() * 1.5 + 0.5;
        this.speedX = (Math.random() - 0.5) * 0.3;
        this.speedY = (Math.random() - 0.5) * 0.3;
        this.opacity = Math.random() * 0.4 + 0.05;
        // 统一绿色粒子
        this.color = [0, 229, 160];
    }
    update() {
        this.x += this.speedX;
        this.y += this.speedY;
        if (this.x < 0 || this.x > canvas.width || this.y < 0 || this.y > canvas.height) {
            this.reset();
        }
    }
    draw() {
        ctx.beginPath();
        ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(' + this.color[0] + ',' + this.color[1] + ',' + this.color[2] + ',' + this.opacity + ')';
        ctx.fill();
    }
}

function initParticles() {
    particles = [];
    var count = Math.min(100, Math.floor((canvas.width * canvas.height) / 15000));
    for (var i = 0; i < count; i++) {
        particles.push(new Particle());
    }
}
initParticles();

function drawConnections() {
    for (var i = 0; i < particles.length; i++) {
        for (var j = i + 1; j < particles.length; j++) {
            var dx = particles[i].x - particles[j].x;
            var dy = particles[i].y - particles[j].y;
            var dist = Math.sqrt(dx * dx + dy * dy);
            if (dist < 100) {
                ctx.beginPath();
                ctx.moveTo(particles[i].x, particles[i].y);
                ctx.lineTo(particles[j].x, particles[j].y);
                ctx.strokeStyle = 'rgba(0, 229, 160, ' + (0.04 * (1 - dist / 100)) + ')';
                ctx.lineWidth = 0.5;
                ctx.stroke();
            }
        }
        // 鼠标连接
        var dxM = particles[i].x - mouseX;
        var dyM = particles[i].y - mouseY;
        var distM = Math.sqrt(dxM * dxM + dyM * dyM);
        if (distM < 160) {
            ctx.beginPath();
            ctx.moveTo(particles[i].x, particles[i].y);
            ctx.lineTo(mouseX, mouseY);
            ctx.strokeStyle = 'rgba(0, 229, 160, ' + (0.1 * (1 - distM / 160)) + ')';
            ctx.lineWidth = 0.6;
            ctx.stroke();
        }
    }
}

function animateParticles() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    particles.forEach(function(p) {
        p.update();
        p.draw();
    });
    drawConnections();
    requestAnimationFrame(animateParticles);
}
animateParticles();

// ====== 打字机效果 ======
var typingTexts = [
    'Coding with AI, Building the Future.',
    'Powered by Linkxzhou · AICoding.',
    'Explore. Create. Innovate.',
    '探索 AI 的无限可能。',
    '用代码构建未来，用热情驱动创新。',
];
var textIndex = 0;
var charIndex = 0;
var isDeleting = false;
var typingEl = document.querySelector('.typing-text');

function typeWriter() {
    var currentText = typingTexts[textIndex];
    if (!isDeleting) {
        typingEl.textContent = currentText.substring(0, charIndex + 1);
        charIndex++;
        if (charIndex === currentText.length) {
            isDeleting = true;
            setTimeout(typeWriter, 2500);
            return;
        }
        setTimeout(typeWriter, 55);
    } else {
        typingEl.textContent = currentText.substring(0, charIndex - 1);
        charIndex--;
        if (charIndex === 0) {
            isDeleting = false;
            textIndex = (textIndex + 1) % typingTexts.length;
            setTimeout(typeWriter, 400);
            return;
        }
        setTimeout(typeWriter, 25);
    }
}
typeWriter();

// ====== 数字递增动画 ======
function animateNumbers() {
    document.querySelectorAll('.stat-number').forEach(function(el) {
        var target = parseInt(el.dataset.target);
        var current = 0;
        var step = Math.max(1, Math.floor(target / 30));
        var timer = setInterval(function() {
            current += step;
            if (current >= target) {
                current = target;
                clearInterval(timer);
            }
            el.textContent = current;
        }, 40);
    });
}
animateNumbers();

// ====== 页面导航 ======
var loadedIframes = {};

function switchSection(sectionId) {
    document.querySelectorAll('.section').forEach(function(s) {
        s.classList.remove('active', 'fade-in');
    });

    var target = document.getElementById(sectionId);
    if (target) {
        target.classList.add('active', 'fade-in');
    }

    // 更新导航高亮
    document.querySelectorAll('.nav-link').forEach(function(link) {
        link.classList.toggle('active', link.dataset.section === sectionId);
    });

    // 懒加载 iframe
    var iframe = document.getElementById('iframe-' + sectionId);
    if (iframe && !loadedIframes[sectionId]) {
        iframe.src = iframe.dataset.src;
        loadedIframes[sectionId] = true;
    }
}

// 导航栏点击
document.querySelectorAll('.nav-link').forEach(function(link) {
    link.addEventListener('click', function(e) {
        if (!this.dataset.section) return; // 无 data-section 的链接直接跳转
        e.preventDefault();
        switchSection(this.dataset.section);
    });
});

// 应用卡片点击
document.querySelectorAll('.app-card').forEach(function(card) {
    card.addEventListener('click', function() {
        if (this.dataset.href) {
            window.location.href = this.dataset.href;
        } else {
            switchSection(this.dataset.section);
        }
    });
});

// 返回按钮
document.querySelectorAll('.back-btn').forEach(function(btn) {
    btn.addEventListener('click', function() {
        switchSection(this.dataset.section);
    });
});

// iframe 刷新
function refreshIframe(id) {
    var iframe = document.getElementById('iframe-' + id);
    if (iframe) {
        iframe.src = iframe.dataset.src;
    }
}

// ====== 移动端菜单 ======
var menuToggle = document.getElementById('menuToggle');
var mobileMenu = document.getElementById('mobileMenu');
var mobileOverlay = document.getElementById('mobileOverlay');

function openMobileMenu() {
    menuToggle.classList.add('active');
    mobileMenu.classList.add('open');
    mobileOverlay.style.display = 'block';
    requestAnimationFrame(function() {
        mobileOverlay.classList.add('open');
    });
    document.body.style.overflow = 'hidden';
}

function closeMobileMenu() {
    menuToggle.classList.remove('active');
    mobileMenu.classList.remove('open');
    mobileOverlay.classList.remove('open');
    setTimeout(function() {
        mobileOverlay.style.display = 'none';
    }, 350);
    document.body.style.overflow = '';
}

if (menuToggle) {
    menuToggle.addEventListener('click', function() {
        if (mobileMenu.classList.contains('open')) {
            closeMobileMenu();
        } else {
            openMobileMenu();
        }
    });
}

if (mobileOverlay) {
    mobileOverlay.addEventListener('click', closeMobileMenu);
}

// 移动端导航链接点击
document.querySelectorAll('.mobile-nav-link').forEach(function(link) {
    link.addEventListener('click', function(e) {
        if (!this.dataset.section) return; // 无 data-section 的链接直接跳转
        e.preventDefault();
        var section = this.dataset.section;
        switchSection(section);
        // 更新移动端导航高亮
        document.querySelectorAll('.mobile-nav-link').forEach(function(l) {
            l.classList.toggle('active', l.dataset.section === section);
        });
        closeMobileMenu();
    });
});

// 修改 switchSection 同步移动端导航状态
var originalSwitchSection = switchSection;
switchSection = function(sectionId) {
    originalSwitchSection(sectionId);
    document.querySelectorAll('.mobile-nav-link').forEach(function(link) {
        link.classList.toggle('active', link.dataset.section === sectionId);
    });
};

// 键盘快捷键
document.addEventListener('keydown', function(e) {
    if (e.key === 'Escape') {
        if (mobileMenu && mobileMenu.classList.contains('open')) {
            closeMobileMenu();
        } else {
            switchSection('home');
        }
    }
});

// 触摸滑动关闭菜单
var touchStartX = 0;
document.addEventListener('touchstart', function(e) {
    touchStartX = e.touches[0].clientX;
}, { passive: true });

document.addEventListener('touchend', function(e) {
    var touchEndX = e.changedTouches[0].clientX;
    var diff = touchEndX - touchStartX;
    // 右滑超过 80px 关闭菜单
    if (diff > 80 && mobileMenu && mobileMenu.classList.contains('open')) {
        closeMobileMenu();
    }
}, { passive: true });

// ====== 滚动显示动画 (Intersection Observer) ======
var heroScroll = document.querySelector('.hero-scroll');
if (heroScroll) {
    var observerOptions = {
        root: heroScroll,
        threshold: 0.15,
        rootMargin: '0px 0px -50px 0px'
    };

    var scrollObserver = new IntersectionObserver(function(entries) {
        entries.forEach(function(entry) {
            if (entry.isIntersecting) {
                entry.target.classList.add('visible');
            }
        });
    }, observerOptions);

    // 观察项目区和终端区
    document.querySelectorAll('.projects-section, .terminal-section').forEach(function(el) {
        scrollObserver.observe(el);
    });
}

// ====== 终端打字动画 ======
(function() {
    var terminalLines = document.querySelectorAll('.terminal-body .terminal-line, .terminal-body .terminal-output');
    if (terminalLines.length === 0) return;

    terminalLines.forEach(function(line, index) {
        line.style.opacity = '0';
        line.style.transform = 'translateX(-10px)';
        line.style.transition = 'all 0.4s ease-out';
    });

    // 当终端区域可见时，逐行显示
    var terminalSection = document.querySelector('.terminal-section');
    if (terminalSection) {
        var terminalObserver = new IntersectionObserver(function(entries) {
            entries.forEach(function(entry) {
                if (entry.isIntersecting) {
                    terminalLines.forEach(function(line, index) {
                        setTimeout(function() {
                            line.style.opacity = '1';
                            line.style.transform = 'translateX(0)';
                        }, index * 200);
                    });
                    terminalObserver.unobserve(entry.target);
                }
            });
        }, { root: heroScroll, threshold: 0.3 });

        terminalObserver.observe(terminalSection);
    }
})();

// ====== 微信二维码弹窗 ======
(function() {
    var wechatTrigger = document.getElementById('wechatTrigger');
    var qrcodeModal = document.getElementById('qrcodeModal');
    var qrcodeOverlay = document.getElementById('qrcodeOverlay');
    var qrcodeClose = document.getElementById('qrcodeClose');

    if (!wechatTrigger || !qrcodeModal) return;

    function openQrcode(e) {
        e.preventDefault();
        e.stopPropagation();
        qrcodeModal.classList.add('open');
    }

    function closeQrcode() {
        qrcodeModal.classList.remove('open');
    }

    wechatTrigger.addEventListener('click', openQrcode);
    qrcodeOverlay.addEventListener('click', closeQrcode);
    qrcodeClose.addEventListener('click', closeQrcode);

    document.addEventListener('keydown', function(e) {
        if (e.key === 'Escape' && qrcodeModal.classList.contains('open')) {
            closeQrcode();
        }
    });
})();

