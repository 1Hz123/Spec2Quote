-- MySQL 8.0 Schema initialization for Spec2Quote
CREATE DATABASE IF NOT EXISTS spec2quote CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE spec2quote;

CREATE TABLE IF NOT EXISTS products (
    id INT AUTO_INCREMENT PRIMARY KEY,
    sku VARCHAR(64) NOT NULL UNIQUE,
    product_name VARCHAR(200) NOT NULL,
    category VARCHAR(80) NOT NULL,
    material VARCHAR(80) NOT NULL,
    spec_summary TEXT NOT NULL,
    base_unit_price DECIMAL(12, 2) NOT NULL,
    currency VARCHAR(8) NOT NULL DEFAULT 'USD',
    moq INT NOT NULL,
    stock_qty INT NOT NULL,
    lead_time_days INT NOT NULL DEFAULT 14,
    source_doc VARCHAR(255) NOT NULL,
    INDEX idx_products_material (material)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS tier_discounts (
    id INT AUTO_INCREMENT PRIMARY KEY,
    sku VARCHAR(64) NOT NULL,
    min_qty INT NOT NULL,
    max_qty INT NULL,
    discount_rate DECIMAL(6, 4) NOT NULL,
    description VARCHAR(200) NOT NULL DEFAULT '',
    INDEX idx_tier_sku (sku),
    CONSTRAINT fk_tier_product FOREIGN KEY (sku) REFERENCES products(sku) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS quote_records (
    id INT AUTO_INCREMENT PRIMARY KEY,
    quote_no VARCHAR(64) NOT NULL UNIQUE,
    customer_inquiry TEXT NOT NULL,
    sku VARCHAR(64) NULL,
    quantity INT NULL,
    trade_term VARCHAR(16) NULL,
    target_port VARCHAR(100) NULL,
    unit_price DECIMAL(12, 2) NULL,
    discount_rate DECIMAL(6, 4) NULL,
    freight_factor DECIMAL(6, 4) NULL,
    total_price DECIMAL(14, 2) NULL,
    currency VARCHAR(8) NOT NULL DEFAULT 'USD',
    status VARCHAR(32) NOT NULL,
    warnings_json TEXT NOT NULL,
    citations_json TEXT NOT NULL,
    trace_json TEXT NOT NULL,
    created_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
    INDEX idx_quote_sku (sku),
    INDEX idx_quote_status (status)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
